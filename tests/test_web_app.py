"""Integration tests for the FastAPI web backend, multi-minute DSP, and frontend assets."""

import io
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from ragapulse.audio_io import get_ffmpeg_exe
from ragapulse.web_app import app, create_app


def test_web_app_core_endpoints() -> None:
    """Verify /, /api/tracks, /api/analyze, /api/filter (all modes), and /api/audio."""
    client = TestClient(app)

    home = client.get("/")
    assert home.status_code == 200
    assert "RagaPulse" in home.text

    css = client.get("/static/styles.css")
    assert css.status_code == 200

    js = client.get("/static/app.js")
    assert js.status_code == 200

    tracks_resp = client.get("/api/tracks")
    assert tracks_resp.status_code == 200
    tracks_json = tracks_resp.json()
    names = {t["filename"] for t in tracks_json["tracks"]}
    assert "01_synth_arpeggio_128bpm.wav" in names
    assert "02_sub_bass_ambient_90bpm.wav" in names
    assert "03_frequency_sweep_chirp.wav" in names

    analyze_resp = client.get("/api/analyze/01_synth_arpeggio_128bpm.wav")
    assert analyze_resp.status_code == 200
    ana_json = analyze_resp.json()
    assert ana_json["filename"] == "01_synth_arpeggio_128bpm.wav"
    assert len(ana_json["analysis"]["bands"]) == 6
    assert len(ana_json["analysis"]["spectrum_bars_db"]) == 64
    assert len(ana_json["analysis"]["spectrogram_db"]) > 0
    assert "primary_profile" in ana_json["profile"]

    for mode, extra in (
        ("raw", {"cutoff": 800}),
        ("lowpass", {"cutoff": 800}),
        ("highpass", {"cutoff": 1200}),
        ("bandpass", {"cutoff": 400, "high_cutoff": 2500}),
    ):
        flt_resp = client.get(
            "/api/filter/01_synth_arpeggio_128bpm.wav",
            params={"mode": mode, **extra},
        )
        assert flt_resp.status_code == 200
        flt_json = flt_resp.json()
        assert flt_json["mode"] == mode
        assert len(flt_json["original_db"]) == 64
        assert len(flt_json["filtered_db"]) == 64

    audio_resp = client.get("/api/audio/01_synth_arpeggio_128bpm.wav")
    assert audio_resp.status_code == 200
    assert audio_resp.headers["content-type"].startswith("audio/")
    assert len(audio_resp.content) > 1000


def test_web_app_multiminute_and_mp4_streaming(tmp_path: Path) -> None:
    """Verify multi-minute audio analysis and MP4 auto-transcoding with HTTP Range support."""
    samples_dir = tmp_path / "samples"
    uploads_dir = tmp_path / "uploads"
    samples_dir.mkdir()
    uploads_dir.mkdir()

    # Generate a 130-second (2m10s) multi-minute WAV file at 22050 Hz
    sr = 22050
    dur = 130
    t = np.linspace(0, dur, dur * sr, endpoint=False)
    long_tone = (0.35 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
    long_wav = samples_dir / "long_2m10s.wav"
    sf.write(long_wav, long_tone, sr, subtype="PCM_16")

    # Generate a short MP4 container via bundled ffmpeg
    ffmpeg_exe = get_ffmpeg_exe()
    assert ffmpeg_exe is not None
    mp4_file = uploads_dir / "encoded_track.mp4"
    short_wav = tmp_path / "short.wav"
    sf.write(short_wav, long_tone[: sr * 2], sr, subtype="PCM_16")
    proc = subprocess.run(
        [ffmpeg_exe, "-y", "-i", str(short_wav), "-c:a", "aac", str(mp4_file)],
        capture_output=True,
        timeout=20,
        check=False,
    )
    assert proc.returncode == 0

    isolated_app = create_app(
        samples_dir=samples_dir,
        uploads_dir=uploads_dir,
        static_dir=Path("static"),
    )
    client = TestClient(isolated_app)

    # Multi-minute track analysis
    long_ana = client.get("/api/analyze/long_2m10s.wav")
    assert long_ana.status_code == 200
    long_json = long_ana.json()
    assert long_json["analysis"]["duration"] == pytest.approx(130.0, abs=0.2)
    assert len(long_json["analysis"]["waveform_envelope"]) <= 200

    # MP4 analysis and Range-enabled WAV streaming
    mp4_ana = client.get("/api/analyze/encoded_track.mp4")
    assert mp4_ana.status_code == 200
    assert mp4_ana.json()["format"] == "MP4"

    full_stream = client.get("/api/audio/encoded_track.mp4")
    assert full_stream.status_code == 200
    assert full_stream.headers["content-type"].startswith("audio/wav")
    assert full_stream.content[:4] == b"RIFF"

    partial_stream = client.get(
        "/api/audio/encoded_track.mp4", headers={"Range": "bytes=0-1023"}
    )
    assert partial_stream.status_code == 206
    assert len(partial_stream.content) == 1024
    assert partial_stream.headers["content-range"].startswith("bytes 0-1023/")


def test_web_app_upload_and_error_handling(tmp_path: Path) -> None:
    """Verify /api/upload saves valid audio into isolated uploads_dir and rejects invalid inputs."""
    isolated_app = create_app(
        samples_dir=Path("samples"),
        uploads_dir=tmp_path / "uploads",
        static_dir=Path("static"),
    )
    client = TestClient(isolated_app)

    sr = 22050
    t = np.linspace(0, 0.5, sr // 2, endpoint=False)
    tone = (0.4 * np.sin(2 * np.pi * 523.25 * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, tone, sr, format="WAV")
    buf.seek(0)

    up_resp = client.post(
        "/api/upload",
        files={"file": ("test_tone.wav", buf.getvalue(), "audio/wav")},
    )
    assert up_resp.status_code == 200
    up_json = up_resp.json()
    assert up_json["filename"] == "test_tone.wav"
    assert (tmp_path / "uploads" / "test_tone.wav").is_file()

    ana = client.get("/api/analyze/test_tone.wav")
    assert ana.status_code == 200

    bad_ext = client.post(
        "/api/upload",
        files={"file": ("malware.exe", b"not audio", "application/octet-stream")},
    )
    assert bad_ext.status_code == 400

    assert client.get("/api/analyze/nonexistent.wav").status_code == 404


def test_static_frontend_assets_integrity() -> None:
    """Verify static HTML, CSS, and JS contain required DOM IDs and fixed canvas rules."""
    html = Path("static/index.html").read_text(encoding="utf-8")
    css = Path("static/styles.css").read_text(encoding="utf-8")
    js = Path("static/app.js").read_text(encoding="utf-8")

    required_ids = [
        "playBtn",
        "trackList",
        "dropZone",
        "fileInput",
        "waveformCanvas",
        "fftCanvas",
        "spectrogramCanvas",
        "radarCanvas",
        "filterCanvas",
        "bandMeters",
        "filterPills",
        "cutoffSlider",
        "highCutoffSlider",
        "audioPlayer",
    ]
    for dom_id in required_ids:
        assert f'id="{dom_id}"' in html

    assert html.count('class="canvas-wrapper') == 5
    assert ".canvas-wrapper" in css
    assert "height: 220px;" in css
    assert "max-height: 220px;" in css
    assert "overflow: hidden;" in css
    assert "display: block;" in css

    assert "clientWidth" in js
    assert "clientHeight" in js
    assert "setTransform" in js
    assert "downsamplePeaks" in js
