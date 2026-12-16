"""Unit tests for audio loading, bundled ffmpeg decoding, and synthetic generation."""

import io
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from ragapulse.audio_io import (
    DEFAULT_SAMPLE_RATE,
    AudioData,
    generate_demo_samples,
    get_ffmpeg_exe,
    load_audio,
    transcode_to_wav_bytes,
)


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


def test_bundled_ffmpeg_mp3_mp4_m4a_decoding_and_metadata(tmp_path: Path) -> None:
    """Verify bundled imageio-ffmpeg decodes MP3, MP4, M4A and extracts metadata tags."""
    ffmpeg_exe = get_ffmpeg_exe()
    assert ffmpeg_exe is not None and Path(ffmpeg_exe).is_file()

    # Create a 2-second stereo 44.1 kHz source WAV
    sr = DEFAULT_SAMPLE_RATE
    t = np.linspace(0, 2.0, 2 * sr, endpoint=False)
    left = 0.5 * np.sin(2 * np.pi * 440.0 * t)
    right = 0.5 * np.sin(2 * np.pi * 660.0 * t)
    src_wav = tmp_path / "source.wav"
    sf.write(src_wav, np.column_stack([left, right]).astype(np.float32), sr, subtype="PCM_16")

    containers = [
        ("clip.mp3", ["-c:a", "libmp3lame", "-q:a", "3"], "MP3"),
        ("clip.mp4", ["-c:a", "aac", "-b:a", "128k"], "MP4"),
        ("clip.m4a", ["-c:a", "aac", "-b:a", "128k"], "M4A"),
    ]
    for filename, codec_args, expected_fmt in containers:
        target = tmp_path / filename
        cmd = [
            ffmpeg_exe,
            "-y",
            "-i",
            str(src_wav),
            "-metadata",
            "title=RagaTest",
            "-metadata",
            "artist=RagaPulse",
            *codec_args,
            str(target),
        ]
        proc = subprocess.run(cmd, capture_output=True, timeout=30, check=False)
        assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")

        loaded = load_audio(target)
        assert loaded.format == expected_fmt
        assert loaded.sample_rate == DEFAULT_SAMPLE_RATE
        assert loaded.channels == 2
        assert loaded.duration == pytest.approx(2.0, abs=0.15)
        assert loaded.samples.dtype == np.float32
        assert float(np.max(np.abs(loaded.samples))) <= 1.0
        assert float(np.max(np.abs(loaded.samples))) > 0.1
        assert loaded.metadata.get("title") == "RagaTest"
        assert loaded.metadata.get("artist") == "RagaPulse"

    # Verify seekable WAV transcoding buffer
    wav_bytes = transcode_to_wav_bytes(tmp_path / "clip.mp4")
    assert wav_bytes[:4] == b"RIFF"
    decoded, dec_sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
    assert dec_sr == DEFAULT_SAMPLE_RATE
    assert len(decoded) > sr


def test_load_audio_errors(tmp_path: Path) -> None:
    """Verify missing or unsupported audio files raise clear exceptions."""
    with pytest.raises(FileNotFoundError):
        load_audio(tmp_path / "missing.wav")

    bad_file = tmp_path / "notes.txt"
    bad_file.write_text("not audio", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported audio format"):
        load_audio(bad_file)
