"""Integration tests for the RagaPulse FastAPI web backend."""

import io
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from ragapulse.web_app import app, create_app


def test_web_app_core_endpoints() -> None:
    """Verify /, /api/tracks, /api/analyze, /api/filter, and /api/audio return HTTP 200."""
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

    filter_resp = client.get(
        "/api/filter/01_synth_arpeggio_128bpm.wav",
        params={"mode": "lowpass", "cutoff": 800},
    )
    assert filter_resp.status_code == 200
    flt_json = filter_resp.json()
    assert flt_json["mode"] == "lowpass"
    assert flt_json["cutoff_hz"] == 800.0
    assert len(flt_json["original_db"]) == 64
    assert len(flt_json["filtered_db"]) == 64

    bp_resp = client.get(
        "/api/filter/01_synth_arpeggio_128bpm.wav",
        params={"mode": "bandpass", "cutoff": 400, "high_cutoff": 2500},
    )
    assert bp_resp.status_code == 200

    audio_resp = client.get("/api/audio/01_synth_arpeggio_128bpm.wav")
    assert audio_resp.status_code == 200
    assert audio_resp.headers["content-type"].startswith("audio/")
    assert len(audio_resp.content) > 1000


def test_web_app_upload_and_error_handling(tmp_path: Path) -> None:
    """Verify /api/upload saves valid audio into isolated uploads_dir and rejects invalid inputs."""
    isolated_app = create_app(
        samples_dir=Path("samples"),
        uploads_dir=tmp_path / "uploads",
        static_dir=Path("static"),
    )
    client = TestClient(isolated_app)

    # Create a tiny valid in-memory WAV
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

    # Uploaded track should now be analyzable
    ana = client.get("/api/analyze/test_tone.wav")
    assert ana.status_code == 200

    # Reject unsupported extension
    bad_ext = client.post(
        "/api/upload",
        files={"file": ("malware.exe", b"not audio", "application/octet-stream")},
    )
    assert bad_ext.status_code == 400

    # Reject missing track
    assert client.get("/api/analyze/nonexistent.wav").status_code == 404
