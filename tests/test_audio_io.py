"""Unit tests for audio loading and synthetic sample generation."""

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from ragapulse.audio_io import DEFAULT_SAMPLE_RATE, AudioData, generate_demo_samples, load_audio


def test_generate_and_load_demo_samples(tmp_path: Path) -> None:
    """Verify synthetic demo samples are generated and load with valid shapes and ranges."""
    sample_dir = tmp_path / "samples"
    created = generate_demo_samples(sample_dir)

    expected_names = {
        "01_synth_arpeggio_128bpm.wav",
        "02_sub_bass_ambient_90bpm.wav",
        "03_frequency_sweep_chirp.wav",
    }
    created_names = {p.name for p in created}
    assert expected_names.issubset(created_names)

    for name in expected_names:
        audio = load_audio(sample_dir / name)
        assert isinstance(audio, AudioData)
        assert audio.sample_rate == DEFAULT_SAMPLE_RATE
        assert audio.duration == pytest.approx(10.0, abs=0.01)
        assert audio.samples.dtype == np.float32
        assert audio.stereo.dtype == np.float32
        assert audio.samples.ndim == 1
        assert audio.stereo.ndim == 2
        assert audio.channels == 2
        assert len(audio.samples) == DEFAULT_SAMPLE_RATE * 10
        assert float(np.max(np.abs(audio.samples))) <= 1.0
        assert float(np.max(np.abs(audio.samples))) > 0.1
        assert not np.isnan(audio.samples).any()


def test_load_audio_flac_and_ogg(tmp_path: Path) -> None:
    """Verify loading FLAC and OGG files converts cleanly to normalized float32."""
    sr = 22050
    t = np.linspace(0, 1.0, sr, endpoint=False)
    sine = (0.5 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)

    for ext in ("flac", "ogg"):
        path = tmp_path / f"tone.{ext}"
        sf.write(path, sine, sr)
        loaded = load_audio(path)
        assert loaded.sample_rate == sr
        assert loaded.channels == 1
        assert loaded.format == ext.upper()
        assert loaded.samples.dtype == np.float32
        assert float(np.max(np.abs(loaded.samples))) <= 1.0


def test_load_audio_errors(tmp_path: Path) -> None:
    """Verify missing or unsupported audio files raise clear exceptions."""
    with pytest.raises(FileNotFoundError):
        load_audio(tmp_path / "missing.wav")

    bad_file = tmp_path / "notes.txt"
    bad_file.write_text("not audio", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported audio format"):
        load_audio(bad_file)
