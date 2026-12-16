"""FastAPI backend serving DSP telemetry, Butterworth filter comparisons, and Web Studio."""

from __future__ import annotations

import mimetypes
import re
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles

from ragapulse.audio_io import SUPPORTED_EXTENSIONS, load_audio, transcode_to_wav_bytes
from ragapulse.classifier import classify_track
from ragapulse.dsp_engine import FilterMode, analyze_audio, compare_filtered_spectrum

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_SAMPLES_DIR = BASE_DIR / "samples"
DEFAULT_UPLOADS_DIR = BASE_DIR / "uploads"
STATIC_DIR = BASE_DIR / "static"

MEDIA_TYPES = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".flac": "audio/flac",
    ".ogg": "audio/ogg",
    ".mp4": "audio/mp4",
    ".m4a": "audio/mp4",
    ".aac": "audio/aac",
}

TRANSCODE_TO_WAV_EXTS = {".mp4", ".aac"}


def _safe_filename(name: str) -> str:
    """Sanitize a filename to a single safe path segment."""
    clean = Path(name).name
    clean = re.sub(r"[^A-Za-z0-9._-]", "_", clean)
    if not clean or clean.startswith("."):
        raise HTTPException(status_code=400, detail="Invalid filename.")
    return clean


def create_app(
    samples_dir: Path | None = None,
    uploads_dir: Path | None = None,
    static_dir: Path | None = None,
) -> FastAPI:
    """Create and configure the RagaPulse FastAPI application."""
    s_dir = (samples_dir or DEFAULT_SAMPLES_DIR).resolve()
    u_dir = (uploads_dir or DEFAULT_UPLOADS_DIR).resolve()
    st_dir = (static_dir or STATIC_DIR).resolve()

    s_dir.mkdir(parents=True, exist_ok=True)
    u_dir.mkdir(parents=True, exist_ok=True)

    api = FastAPI(
        title="RagaPulse DSP Studio",
        description="Interactive Digital Signal Processing audio analyzer and spectrum studio.",
        version="0.1.0",
    )

    if st_dir.exists():
        api.mount("/static", StaticFiles(directory=str(st_dir)), name="static")

    wav_cache: dict[tuple[str, int], bytes] = {}

    def _resolve_track_path(filename: str) -> Path:
        safe_name = Path(filename).name
        if safe_name != filename:
            raise HTTPException(status_code=400, detail="Invalid track filename.")
        for directory in (u_dir, s_dir):
            candidate = (directory / safe_name).resolve()
            if (
                candidate.parent == directory
                and candidate.is_file()
                and candidate.suffix.lower() in SUPPORTED_EXTENSIONS
            ):
                return candidate
        raise HTTPException(status_code=404, detail=f"Track '{safe_name}' not found.")

    @api.get("/", response_class=HTMLResponse)
    def serve_index() -> FileResponse:
        index_path = st_dir / "index.html"
        if not index_path.is_file():
            raise HTTPException(status_code=404, detail="Frontend index.html not found.")
        return FileResponse(index_path, media_type="text/html")

    @api.get("/api/tracks")
    def list_tracks() -> dict[str, Any]:
        tracks: list[dict[str, Any]] = []
        seen: set[str] = set()
        for source, directory in (("sample", s_dir), ("upload", u_dir)):
            if not directory.exists():
                continue
            for p in sorted(directory.iterdir()):
                if not p.is_file() or p.suffix.lower() not in SUPPORTED_EXTENSIONS:
                    continue
                if p.name in seen:
                    continue
                seen.add(p.name)
                tracks.append(
                    {
                        "filename": p.name,
                        "source": source,
                        "format": p.suffix.lstrip(".").upper(),
                        "size_bytes": p.stat().st_size,
                    }
                )
        return {"tracks": tracks, "count": len(tracks)}

    @api.get("/api/analyze/{filename}")
    def analyze_track(filename: str) -> dict[str, Any]:
        track_path = _resolve_track_path(filename)
        audio = load_audio(track_path)
        analysis = analyze_audio(audio.samples, audio.sample_rate)
        profile = classify_track(analysis)
        return {
            "filename": audio.filename,
            "format": audio.format,
            "channels": audio.channels,
            "metadata": audio.metadata,
            "analysis": analysis.to_dict(),
            "profile": profile.to_dict(),
        }

    @api.get("/api/filter/{filename}")
    def filter_track(
        filename: str,
        mode: Annotated[
            FilterMode, Query(description="raw, lowpass, highpass, or bandpass")
        ] = "lowpass",
        cutoff: Annotated[float, Query(ge=20.0, le=20000.0)] = 800.0,
        high_cutoff: Annotated[float | None, Query(ge=40.0, le=20000.0)] = None,
    ) -> dict[str, Any]:
        track_path = _resolve_track_path(filename)
        audio = load_audio(track_path)
        return compare_filtered_spectrum(
            audio.samples,
            audio.sample_rate,
            mode=mode,
            cutoff=cutoff,
            high_cutoff=high_cutoff,
        )

    @api.get("/api/audio/{filename}")
    def stream_audio(
        filename: str,
        request: Request,
        transcode: Annotated[bool, Query(description="Force WAV transcode for playback")] = False,
    ) -> Response:
        track_path = _resolve_track_path(filename)
        ext = track_path.suffix.lower()
        if transcode or ext in TRANSCODE_TO_WAV_EXTS:
            stat = track_path.stat()
            cache_key = (str(track_path), stat.st_mtime_ns)
            wav_bytes = wav_cache.get(cache_key)
            if wav_bytes is None:
                wav_bytes = transcode_to_wav_bytes(track_path)
                if len(wav_cache) >= 8:
                    wav_cache.clear()
                wav_cache[cache_key] = wav_bytes

            total_len = len(wav_bytes)
            base_headers = {
                "Content-Disposition": f'inline; filename="{track_path.stem}.wav"',
                "Accept-Ranges": "bytes",
            }
            range_hdr = request.headers.get("range")
            if range_hdr and range_hdr.startswith("bytes="):
                spec = range_hdr.removeprefix("bytes=").split(",")[0].strip()
                start_s, _, end_s = spec.partition("-")
                start = int(start_s) if start_s else 0
                end = int(end_s) if end_s else total_len - 1
                start = max(0, min(start, total_len - 1))
                end = max(start, min(end, total_len - 1))
                chunk = wav_bytes[start : end + 1]
                return Response(
                    content=chunk,
                    status_code=206,
                    media_type="audio/wav",
                    headers={
                        **base_headers,
                        "Content-Range": f"bytes {start}-{end}/{total_len}",
                        "Content-Length": str(len(chunk)),
                    },
                )
            return Response(
                content=wav_bytes,
                media_type="audio/wav",
                headers={**base_headers, "Content-Length": str(total_len)},
            )
        media_type = MEDIA_TYPES.get(ext) or mimetypes.guess_type(track_path)[0] or "audio/wav"
        return FileResponse(track_path, media_type=media_type, filename=track_path.name)

    @api.post("/api/upload")
    async def upload_track(file: Annotated[UploadFile, File(...)]) -> dict[str, Any]:
        if not file.filename:
            raise HTTPException(status_code=400, detail="Missing uploaded filename.")
        safe_name = _safe_filename(file.filename)
        ext = Path(safe_name).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported audio format '{ext}'. Allowed: {sorted(SUPPORTED_EXTENSIONS)}",
            )

        dest = (u_dir / safe_name).resolve()
        if dest.parent != u_dir:
            raise HTTPException(status_code=400, detail="Invalid upload destination.")

        contents = await file.read()
        if not contents:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        dest.write_bytes(contents)

        # Validate that the uploaded file actually decodes cleanly
        try:
            audio = load_audio(dest)
        except Exception as exc:
            dest.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail=f"Invalid audio file: {exc}") from exc

        return {
            "filename": dest.name,
            "source": "upload",
            "format": audio.format,
            "duration": round(audio.duration, 3),
            "sample_rate": audio.sample_rate,
        }

    return api


app = create_app()
