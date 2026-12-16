"""Audio loading, metadata extraction, and synthetic test-signal generation."""

from __future__ import annotations

import io
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import mutagen
import numpy as np
import soundfile as sf
from scipy.io import wavfile
from scipy.signal import chirp

SUPPORTED_EXTENSIONS = {".wav", ".flac", ".ogg", ".mp3", ".mp4", ".m4a", ".aac"}
DEFAULT_SAMPLE_RATE = 44100


@dataclass(slots=True)
class AudioData:
    """Container for normalized audio waveform data and file metadata."""

    samples: np.ndarray  # Mono float32 array in [-1.0, 1.0]
    stereo: np.ndarray  # Float32 array of shape (n_samples, channels)
    sample_rate: int
    channels: int
    duration: float
    file_path: Path
    filename: str
    format: str
    metadata: dict[str, str] = field(default_factory=dict)


def _normalize_to_float32(data: np.ndarray) -> np.ndarray:
    """Convert raw PCM or float audio array to float32 clipped to [-1.0, 1.0]."""
    arr = np.asarray(data)
    if np.issubdtype(arr.dtype, np.integer):
        info = np.iinfo(arr.dtype)
        scale = float(max(abs(info.min), info.max))
        arr = arr.astype(np.float32) / scale
    else:
        arr = arr.astype(np.float32)

    if arr.size == 0:
        return arr

    # Replace any NaN/Inf safely and guard against >1.0 float excursions
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    peak = float(np.max(np.abs(arr)))
    if peak > 1.0:
        arr = arr / peak
    return arr


def _extract_tags(path: Path) -> dict[str, str]:
    """Extract common audio tags via mutagen with safe fallback."""
    tags: dict[str, str] = {}
    try:
        audio_file = mutagen.File(path, easy=True)
        if audio_file is None:
            return tags
        for key in ("title", "artist", "album", "genre", "date"):
            val = audio_file.get(key)
            if val:
                tags[key] = ", ".join(str(v) for v in val) if isinstance(val, list) else str(val)
    except Exception:
        # Un-tagged or plain WAV files may not parse with easy=True; return empty dict cleanly.
        return {}
    return tags


def get_ffmpeg_exe() -> str | None:
    """Return path to bundled imageio-ffmpeg binary, falling back to system PATH."""
    try:
        import imageio_ffmpeg

        bundled = imageio_ffmpeg.get_ffmpeg_exe()
        if bundled and Path(bundled).is_file():
            return bundled
    except Exception:
        pass
    return shutil.which("ffmpeg")


def _decode_with_ffmpeg(path: Path) -> tuple[np.ndarray, int]:
    """Decode compressed/container audio (.mp4/.m4a/.aac/.mp3) in memory via ffmpeg."""
    ffmpeg_bin = get_ffmpeg_exe()
    if not ffmpeg_bin:
        raise RuntimeError(
            f"Could not decode '{path.name}' with soundfile and ffmpeg is not available."
        )
    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-i",
            str(path),
            "-vn",
            "-f",
            "wav",
            "-acodec",
            "pcm_s16le",
            "-ar",
            str(DEFAULT_SAMPLE_RATE),
            "pipe:1",
        ],
        capture_output=True,
        timeout=60,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg failed decoding '{path.name}': {err}")
    data, sr = sf.read(io.BytesIO(proc.stdout), dtype="float32", always_2d=True)
    return data, int(sr)


def transcode_to_wav_bytes(file_path: str | Path) -> bytes:
    """Load any supported audio/video-audio file and encode seekable PCM_16 WAV bytes."""
    audio = load_audio(file_path)
    buf = io.BytesIO()
    sf.write(buf, audio.stereo, audio.sample_rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def load_audio(file_path: str | Path) -> AudioData:
    """Load WAV, FLAC, OGG, MP3, MP4, M4A, or AAC into normalized float32 AudioData."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported audio format '{ext}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    raw_data: np.ndarray
    sample_rate: int
    try:
        raw_data, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    except Exception:
        if ext == ".wav":
            sample_rate, wav_arr = wavfile.read(path)
            raw_data = wav_arr if wav_arr.ndim == 2 else wav_arr[:, np.newaxis]
        else:
            raw_data, sample_rate = _decode_with_ffmpeg(path)

    stereo = _normalize_to_float32(raw_data)
    if stereo.ndim == 1:
        stereo = stereo[:, np.newaxis]

    channels = int(stereo.shape[1])
    mono = np.mean(stereo, axis=1, dtype=np.float32) if channels > 1 else stereo[:, 0].copy()
    duration = float(len(mono) / sample_rate) if sample_rate > 0 else 0.0

    return AudioData(
        samples=mono,
        stereo=stereo,
        sample_rate=int(sample_rate),
        channels=channels,
        duration=duration,
        file_path=path,
        filename=path.name,
        format=ext.lstrip(".").upper(),
        metadata=_extract_tags(path),
    )


def _adsr_envelope(
    length: int, sr: int, attack: float = 0.005, release: float = 0.12
) -> np.ndarray:
    """Generate a smooth percussive/plucked attack-decay envelope."""
    if length <= 0:
        return np.zeros(0, dtype=np.float32)
    env = np.ones(length, dtype=np.float32)
    att_samples = min(length, max(1, int(attack * sr)))
    env[:att_samples] = np.linspace(0.0, 1.0, att_samples, dtype=np.float32)
    rel_samples = max(1, length - att_samples)
    decay_rate = -np.log(0.01) / max(release * sr, 1.0)
    t_rel = np.arange(rel_samples, dtype=np.float32)
    env[att_samples:] = np.exp(-decay_rate * t_rel)
    return env


def _synthesize_arpeggio_128bpm(
    duration: float = 10.0, sr: int = DEFAULT_SAMPLE_RATE
) -> np.ndarray:
    """Generate layered 128 BPM harmonic synth arpeggio with kick, snare, and hi-hat."""
    n_samples = int(duration * sr)
    t = np.arange(n_samples, dtype=np.float64) / sr
    mix = np.zeros(n_samples, dtype=np.float64)
    rng = np.random.default_rng(42)

    beat_dur = 60.0 / 128.0  # 0.46875 s per beat
    step_dur = beat_dur / 2.0  # 8th-note arpeggio
    # A minor pentatonic / Dorian arpeggio (Hz)
    arp_notes = [220.0, 261.63, 329.63, 392.00, 440.0, 523.25, 659.25, 523.25]

    step_idx = 0
    while step_idx * step_dur < duration:
        start_time = step_idx * step_dur
        start_idx = int(start_time * sr)
        note_len = min(int(step_dur * 0.92 * sr), n_samples - start_idx)
        if note_len <= 0:
            break
        freq = arp_notes[step_idx % len(arp_notes)]
        nt = np.arange(note_len, dtype=np.float64) / sr
        # Additive saw-like harmonic synth (fundamentals + 2nd, 3rd, 4th harmonics)
        wave = (
            0.55 * np.sin(2 * np.pi * freq * nt)
            + 0.25 * np.sin(2 * np.pi * 2 * freq * nt)
            + 0.14 * np.sin(2 * np.pi * 3 * freq * nt)
            + 0.08 * np.sin(2 * np.pi * 4 * freq * nt)
        )
        env = _adsr_envelope(note_len, sr, attack=0.004, release=0.14)
        mix[start_idx : start_idx + note_len] += 0.35 * wave * env
        step_idx += 1

    # Four-on-the-floor kick drum + offbeat snare + 8th hi-hat
    beat_idx = 0
    while beat_idx * beat_dur < duration:
        b_start = int(beat_idx * beat_dur * sr)
        # Kick on every beat
        kick_len = min(int(0.22 * sr), n_samples - b_start)
        if kick_len > 0:
            kt = np.arange(kick_len, dtype=np.float64) / sr
            # Exponential pitch drop from 140 Hz -> 48 Hz
            f_inst = 48.0 + 92.0 * np.exp(-kt / 0.045)
            phase = 2.0 * np.pi * np.cumsum(f_inst) / sr
            kick = np.sin(phase) * np.exp(-kt / 0.085)
            # Subtle transient click for crisp onset
            click = np.exp(-kt / 0.004) * 0.35
            mix[b_start : b_start + kick_len] += 0.75 * (kick + click)

        # Snare on beats 2 and 4 (1, 3 zero-indexed)
        if beat_idx % 2 == 1:
            snare_len = min(int(0.18 * sr), n_samples - b_start)
            if snare_len > 0:
                st = np.arange(snare_len, dtype=np.float64) / sr
                body = 0.4 * np.sin(2 * np.pi * 195.0 * st) * np.exp(-st / 0.05)
                noise = 0.55 * rng.standard_normal(snare_len) * np.exp(-st / 0.065)
                mix[b_start : b_start + snare_len] += 0.45 * (body + noise)

        # Off-beat hi-hat
        hat_start = int((beat_idx + 0.5) * beat_dur * sr)
        hat_len = min(int(0.06 * sr), n_samples - hat_start)
        if hat_start < n_samples and hat_len > 2:
            ht = np.arange(hat_len, dtype=np.float64) / sr
            raw_hat = rng.standard_normal(hat_len)
            # Simple high-pass via first-order difference
            hp_hat = np.diff(raw_hat, prepend=0.0)
            mix[hat_start : hat_start + hat_len] += 0.22 * hp_hat * np.exp(-ht / 0.018)

        beat_idx += 1

    # Soft limiter normalization
    peak = float(np.max(np.abs(mix)))
    if peak > 0:
        mix = 0.88 * mix / peak
    # Create subtle stereo width via gentle phase/delay difference on right channel
    delay = int(0.0004 * sr)
    right = np.roll(mix, delay)
    right[:delay] = mix[:delay]
    stereo = np.column_stack([mix, 0.92 * right + 0.08 * np.sin(2 * np.pi * 0.25 * t) * mix])
    return np.clip(stereo, -0.98, 0.98).astype(np.float32)


def _synthesize_sub_bass_ambient(
    duration: float = 10.0, sr: int = DEFAULT_SAMPLE_RATE
) -> np.ndarray:
    """Generate deep sub-bass sweep, warm mid pads, and slow 90 BPM pulse."""
    n_samples = int(duration * sr)
    t = np.arange(n_samples, dtype=np.float64) / sr

    # Sub-bass sine + gentle 2nd harmonic triangle sweep between 38 Hz and 72 Hz
    sub_freq = 50.0 + 18.0 * np.sin(2 * np.pi * 0.15 * t)
    sub_phase = 2.0 * np.pi * np.cumsum(sub_freq) / sr
    sub = 0.55 * np.sin(sub_phase) + 0.15 * np.sin(2.0 * sub_phase)

    # Warm mid pads (C2/G2/D3/E3 lush cluster with slow LFO breathing)
    lfo = 0.65 + 0.35 * np.sin(2 * np.pi * 0.2 * t)
    pad = (
        0.18 * np.sin(2 * np.pi * 130.81 * t)
        + 0.14 * np.sin(2 * np.pi * 196.00 * t)
        + 0.12 * np.sin(2 * np.pi * 293.66 * t)
        + 0.09 * np.sin(2 * np.pi * 329.63 * t)
    ) * lfo

    # Slow 90 BPM warm pulse (every 0.6667 s)
    pulse = np.zeros(n_samples, dtype=np.float64)
    beat_dur = 60.0 / 90.0
    beat_idx = 0
    while beat_idx * beat_dur < duration:
        start = int(beat_idx * beat_dur * sr)
        plen = min(int(0.32 * sr), n_samples - start)
        if plen > 0:
            pt = np.arange(plen, dtype=np.float64) / sr
            f_p = 45.0 + 40.0 * np.exp(-pt / 0.06)
            p_phase = 2.0 * np.pi * np.cumsum(f_p) / sr
            pulse[start : start + plen] += 0.45 * np.sin(p_phase) * np.exp(-pt / 0.15)
        beat_idx += 1

    left = sub + pad + pulse
    right = sub + 0.96 * pad * np.cos(0.15 * np.sin(2 * np.pi * 0.1 * t)) + pulse
    stereo = np.column_stack([left, right])
    peak = float(np.max(np.abs(stereo)))
    if peak > 0:
        stereo = 0.88 * stereo / peak
    return stereo.astype(np.float32)


def _synthesize_chirp_diagnostic(
    duration: float = 10.0, sr: int = DEFAULT_SAMPLE_RATE
) -> np.ndarray:
    """Generate 20 Hz -> 16 kHz logarithmic chirp plus periodic impulse clicks."""
    n_samples = int(duration * sr)
    t = np.arange(n_samples, dtype=np.float64) / sr
    sweep = 0.72 * chirp(t, f0=20.0, f1=16000.0, t1=duration, method="logarithmic")

    # Apply 10ms fade-in/out to prevent boundary discontinuity
    fade_len = int(0.01 * sr)
    sweep[:fade_len] *= np.linspace(0.0, 1.0, fade_len)
    sweep[-fade_len:] *= np.linspace(1.0, 0.0, fade_len)

    # Periodic sharp impulse clicks every 1.0 s (for transient/onset validation)
    for sec in range(1, int(duration)):
        idx = sec * sr
        if idx + 8 < n_samples:
            sweep[idx : idx + 6] = np.array([0.92, -0.65, 0.35, -0.15, 0.05, 0.0])

    stereo = np.column_stack([sweep, sweep]).astype(np.float32)
    return stereo


def generate_demo_samples(
    output_dir: str | Path = Path("samples"),
    include_mp3: bool = False,
) -> list[Path]:
    """Generate 3 synthetic 10-second 44.1 kHz WAV test tracks in output_dir."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    generators = [
        ("01_synth_arpeggio_128bpm.wav", _synthesize_arpeggio_128bpm),
        ("02_sub_bass_ambient_90bpm.wav", _synthesize_sub_bass_ambient),
        ("03_frequency_sweep_chirp.wav", _synthesize_chirp_diagnostic),
    ]

    created_paths: list[Path] = []
    for filename, fn in generators:
        target = out_path / filename
        audio = fn(duration=10.0, sr=DEFAULT_SAMPLE_RATE)
        sf.write(target, audio, DEFAULT_SAMPLE_RATE, subtype="PCM_16")
        created_paths.append(target)

    # Optional MP3 export of the first track when explicitly requested
    ffmpeg_bin = get_ffmpeg_exe() if include_mp3 else None
    if ffmpeg_bin and created_paths:
        mp3_target = out_path / "01_synth_arpeggio_128bpm.mp3"
        proc = subprocess.run(
            [ffmpeg_bin, "-y", "-i", str(created_paths[0]), "-q:a", "2", str(mp3_target)],
            capture_output=True,
            timeout=20,
            check=False,
        )
        if proc.returncode == 0 and mp3_target.exists():
            created_paths.append(mp3_target)

    return created_paths
