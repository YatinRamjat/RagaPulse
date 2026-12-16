"""Core NumPy/SciPy DSP engine: FFT, STFT spectrogram, 6-band energy, BPM, and filters."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np
from scipy.fft import rfft, rfftfreq
from scipy.signal import butter, sosfiltfilt, stft

EPS = 1e-12

FREQUENCY_BANDS: list[tuple[str, float, float]] = [
    ("Sub-Bass", 20.0, 60.0),
    ("Bass", 60.0, 250.0),
    ("Low-Mid", 250.0, 500.0),
    ("Mid/Vocals", 500.0, 2000.0),
    ("Presence", 2000.0, 6000.0),
    ("Brilliance/Air", 6000.0, 20000.0),
]

FilterMode = Literal["raw", "lowpass", "highpass", "bandpass"]


@dataclass(slots=True)
class BandEnergy:
    """Energy breakdown for a single perceptual frequency band."""

    name: str
    low_hz: float
    high_hz: float
    percentage: float
    level_db: float


@dataclass(slots=True)
class DSPAnalysis:
    """Complete spectral, temporal, and rhythmic DSP analysis result."""

    sample_rate: int
    duration: float
    is_silent: bool
    fft_freqs: list[float]
    fft_magnitudes_db: list[float]
    spectrum_bars_hz: list[float]
    spectrum_bars_db: list[float]
    bands: list[BandEnergy]
    spectral_centroid_hz: float
    spectral_rolloff_hz: float
    zero_crossing_rate: float
    rms_level: float
    rms_db: float
    peak_db: float
    crest_factor_db: float
    dynamic_range_db: float
    estimated_bpm: float
    bpm_confidence: float
    onset_envelope: list[float]
    waveform_envelope: list[float]
    spectrogram_times: list[float]
    spectrogram_freqs: list[float]
    spectrogram_db: list[list[float]]

    def to_dict(self) -> dict[str, Any]:
        """Convert analysis into a JSON-serializable dictionary."""
        return asdict(self)


def compute_fft(
    samples: np.ndarray,
    sample_rate: int,
    n_fft: int = 8192,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Hann-windowed single-sided FFT returning (freqs_hz, magnitudes, magnitudes_db).

    For signals longer than ``n_fft``, averages Welch-style overlapping segments so the
    spectrum represents the full track rather than just the opening slice.
    """
    arr = np.asarray(samples, dtype=np.float64)
    if arr.size == 0 or sample_rate <= 0:
        freqs = rfftfreq(n_fft, d=1.0 / max(sample_rate, 1))
        zeros = np.zeros_like(freqs)
        return freqs, zeros, np.full_like(freqs, -120.0)

    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    win_len = min(n_fft, max(64, len(arr)))
    # Round up to next power of 2 if signal was short, for crisp frequency resolution
    fft_size = max(n_fft, 1 << (win_len - 1).bit_length())
    window = np.hanning(win_len)
    win_norm = float(np.sum(window)) / 2.0

    if len(arr) <= win_len:
        padded = np.zeros(fft_size, dtype=np.float64)
        padded[: len(arr)] = arr * np.hanning(len(arr))
        norm = max(float(np.sum(np.hanning(len(arr)))) / 2.0, EPS)
        mag = np.abs(rfft(padded)) / norm
    else:
        hop = max(1, win_len // 2)
        starts = range(0, len(arr) - win_len + 1, hop)
        power_acc = np.zeros(fft_size // 2 + 1, dtype=np.float64)
        count = 0
        for start in starts:
            seg = arr[start : start + win_len] * window
            spec = np.abs(rfft(seg, n=fft_size)) / max(win_norm, EPS)
            power_acc += spec**2
            count += 1
        mag = np.sqrt(power_acc / max(count, 1))

    freqs = rfftfreq(fft_size, d=1.0 / sample_rate)
    mag_db = 20.0 * np.log10(np.maximum(mag, 1e-6))
    return freqs, mag, mag_db


def compute_log_spectrum_bars(
    freqs: np.ndarray,
    mag_db: np.ndarray,
    num_bars: int = 64,
    f_min: float = 20.0,
    f_max: float = 20000.0,
) -> tuple[list[float], list[float]]:
    """Aggregate FFT spectrum into log-spaced frequency bars for visualizers."""
    if len(freqs) == 0 or len(mag_db) == 0:
        return [f_min] * num_bars, [-120.0] * num_bars

    nyquist = float(freqs[-1])
    hi = min(f_max, nyquist)
    lo = min(f_min, hi * 0.5)
    edges = np.geomspace(max(lo, 1.0), max(hi, 2.0), num_bars + 1)

    centers: list[float] = []
    bars_db: list[float] = []
    for i in range(num_bars):
        f_lo, f_hi = edges[i], edges[i + 1]
        centers.append(round(float(np.sqrt(f_lo * f_hi)), 2))
        mask = (freqs >= f_lo) & (freqs < f_hi)
        if np.any(mask):
            bars_db.append(round(float(np.max(mag_db[mask])), 2))
        else:
            idx = int(np.argmin(np.abs(freqs - centers[-1])))
            bars_db.append(round(float(mag_db[idx]), 2))

    return centers, bars_db


def compute_band_energies(freqs: np.ndarray, magnitudes: np.ndarray) -> list[BandEnergy]:
    """Compute 6-band frequency energy distribution in percentage and dB."""
    power = np.asarray(magnitudes, dtype=np.float64) ** 2
    valid_mask = (freqs >= FREQUENCY_BANDS[0][1]) & (freqs <= FREQUENCY_BANDS[-1][2])
    total_band_power = float(np.sum(power[valid_mask]))

    results: list[BandEnergy] = []
    for idx, (name, low_hz, high_hz) in enumerate(FREQUENCY_BANDS):
        if idx == len(FREQUENCY_BANDS) - 1:
            mask = (freqs >= low_hz) & (freqs <= high_hz)
        else:
            mask = (freqs >= low_hz) & (freqs < high_hz)

        band_power = float(np.sum(power[mask])) if np.any(mask) else 0.0
        pct = (band_power / total_band_power * 100.0) if total_band_power > EPS else 0.0
        # Mean power per bin converted to dBFS-like scale
        mean_power = float(np.mean(power[mask])) if np.any(mask) else EPS
        level_db = 10.0 * np.log10(max(mean_power, 1e-12))
        results.append(
            BandEnergy(
                name=name,
                low_hz=low_hz,
                high_hz=high_hz,
                percentage=round(pct, 2),
                level_db=round(float(level_db), 2),
            )
        )
    return results


def compute_spectrogram(
    samples: np.ndarray,
    sample_rate: int,
    nperseg: int = 1024,
    max_time_frames: int = 120,
    max_freq_bins: int = 64,
) -> tuple[list[float], list[float], list[list[float]]]:
    """Compute downsampled STFT spectrogram (times, freqs, dB matrix[freq][time])."""
    arr = np.asarray(samples, dtype=np.float64)
    if arr.size < 16 or sample_rate <= 0:
        return [0.0], [0.0], [[-120.0]]

    seg_len = min(nperseg, len(arr))
    noverlap = int(seg_len * 0.75)
    f, t, zxx = stft(arr, fs=sample_rate, window="hann", nperseg=seg_len, noverlap=noverlap)
    mag = np.abs(zxx)
    db_matrix = 20.0 * np.log10(np.maximum(mag, 1e-6))

    # Restrict to audible range up to 16 kHz (or Nyquist)
    max_hz = min(16000.0, float(sample_rate) / 2.0)
    f_mask = (f >= 20.0) & (f <= max_hz)
    if np.any(f_mask):
        f = f[f_mask]
        db_matrix = db_matrix[f_mask, :]

    # Downsample frequency axis onto log-spaced buckets for visual clarity
    n_freq_out = min(max_freq_bins, len(f))
    if len(f) > n_freq_out and n_freq_out >= 2:
        edges = np.geomspace(max(float(f[0]), 20.0), max(float(f[-1]), 21.0), n_freq_out + 1)
        out_freqs: list[float] = []
        binned_rows: list[np.ndarray] = []
        for i in range(n_freq_out):
            mask = (f >= edges[i]) & (f <= edges[i + 1])
            if np.any(mask):
                binned_rows.append(np.max(db_matrix[mask, :], axis=0))
                out_freqs.append(round(float(np.sqrt(edges[i] * edges[i + 1])), 1))
        if binned_rows:
            db_matrix = np.vstack(binned_rows)
            f_out = out_freqs
        else:
            f_out = [round(float(x), 1) for x in f]
    else:
        f_out = [round(float(x), 1) for x in f]

    # Downsample time axis uniformly
    n_time_out = min(max_time_frames, db_matrix.shape[1])
    if db_matrix.shape[1] > n_time_out and n_time_out >= 1:
        t_chunks = np.array_split(np.arange(db_matrix.shape[1]), n_time_out)
        db_matrix = np.column_stack([np.max(db_matrix[:, ch], axis=1) for ch in t_chunks])
        t_out = [round(float(np.mean(t[ch])), 3) for ch in t_chunks]
    else:
        t_out = [round(float(x), 3) for x in t]

    matrix_list = [[round(float(val), 2) for val in row] for row in db_matrix]
    return t_out, f_out, matrix_list


def compute_spectral_centroid_and_rolloff(
    freqs: np.ndarray,
    magnitudes: np.ndarray,
    rolloff_percent: float = 0.85,
) -> tuple[float, float]:
    """Compute Power Spectral Centroid (Hz) and Spectral Rolloff (Hz) at rolloff_percent."""
    mag = np.asarray(magnitudes, dtype=np.float64)
    audible = freqs <= 20000.0
    f_use = freqs[audible] if np.any(audible) else freqs
    m_use = mag[audible] if np.any(audible) else mag

    power = m_use**2
    total_energy = float(np.sum(power))
    if total_energy <= EPS:
        return 0.0, 0.0

    centroid = float(np.sum(f_use * power) / total_energy)

    cum_energy = np.cumsum(power)
    threshold = rolloff_percent * total_energy
    idx = int(np.searchsorted(cum_energy, threshold, side="left"))
    idx = min(idx, len(f_use) - 1)
    rolloff = float(f_use[idx])
    return round(centroid, 2), round(rolloff, 2)


def compute_zero_crossing_rate(samples: np.ndarray) -> float:
    """Compute global Zero-Crossing Rate in [0.0, 1.0]."""
    arr = np.asarray(samples, dtype=np.float64)
    if arr.size < 2:
        return 0.0
    # Avoid counting near-zero noise floor crossings on silent signals
    if float(np.max(np.abs(arr))) < 1e-6:
        return 0.0
    signs = np.signbit(arr)
    crossings = np.count_nonzero(signs[1:] != signs[:-1])
    return round(float(crossings / (len(arr) - 1)), 5)


def compute_dynamics(
    samples: np.ndarray, sample_rate: int
) -> tuple[float, float, float, float, float, list[float]]:
    """Compute RMS level, RMS dB, peak dB, crest factor dB, dynamic range dB, and envelope."""
    arr = np.asarray(samples, dtype=np.float64)
    if arr.size == 0:
        return 0.0, -120.0, -120.0, 0.0, 0.0, [0.0]

    peak = float(np.max(np.abs(arr)))
    rms = float(np.sqrt(np.mean(arr**2)))
    if peak < 1e-7 or rms < 1e-8:
        return 0.0, -120.0, -120.0, 0.0, 0.0, [0.0] * 64

    rms_db = 20.0 * np.log10(max(rms, 1e-6))
    peak_db = 20.0 * np.log10(max(peak, 1e-6))
    crest_db = max(0.0, peak_db - rms_db)

    # Frame-level RMS for dynamic range (95th vs 10th percentile active frames)
    frame_len = max(256, int(0.05 * max(sample_rate, 1)))
    if len(arr) >= frame_len:
        n_frames = len(arr) // frame_len
        trimmed = arr[: n_frames * frame_len].reshape(n_frames, frame_len)
        frame_rms = np.sqrt(np.mean(trimmed**2, axis=1))
        active = frame_rms[frame_rms > 1e-5]
        if active.size >= 4:
            frame_dbs = 20.0 * np.log10(active)
            dyn_range = float(np.percentile(frame_dbs, 95) - np.percentile(frame_dbs, 10))
        else:
            dyn_range = crest_db
    else:
        dyn_range = crest_db

    # Downsampled waveform envelope (~180 points) for visualization
    n_env = min(180, len(arr))
    chunks = np.array_split(np.abs(arr), n_env)
    envelope = [round(float(np.max(ch)), 4) for ch in chunks]

    return (
        round(rms, 5),
        round(rms_db, 2),
        round(peak_db, 2),
        round(crest_db, 2),
        round(max(0.0, dyn_range), 2),
        envelope,
    )


def estimate_bpm_and_onsets(
    samples: np.ndarray,
    sample_rate: int,
    bpm_min: float = 65.0,
    bpm_max: float = 185.0,
) -> tuple[float, float, list[float]]:
    """Estimate tempo (BPM), confidence [0, 1], and normalized onset envelope."""
    arr = np.asarray(samples, dtype=np.float64)
    if arr.size < max(sample_rate, 2048) or float(np.max(np.abs(arr))) < 1e-5:
        return 0.0, 0.0, [0.0] * 64

    nperseg = 1024
    hop = 512
    noverlap = nperseg - hop
    _, _, zxx = stft(arr, fs=sample_rate, window="hann", nperseg=nperseg, noverlap=noverlap)
    # Log-compressed magnitude spectral flux (super-flux style positive half-wave difference)
    log_mag = np.log1p(100.0 * np.abs(zxx))
    flux = np.sum(np.maximum(0.0, np.diff(log_mag, axis=1, prepend=log_mag[:, :1])), axis=0)

    # Also incorporate low-band energy transient flux for heavy kick-driven signals
    low_bins = max(2, zxx.shape[0] // 16)
    low_flux = np.sum(
        np.maximum(0.0, np.diff(log_mag[:low_bins, :], axis=1, prepend=log_mag[:low_bins, :1])),
        axis=0,
    )
    onset = 0.65 * flux + 0.35 * low_flux

    onset_max = float(np.max(onset))
    if onset_max <= EPS:
        return 0.0, 0.0, [0.0] * 64

    onset_norm = onset / onset_max
    # Downsample onset envelope for export
    n_out = min(120, len(onset_norm))
    env_chunks = np.array_split(onset_norm, n_out)
    onset_export = [round(float(np.max(c)), 4) for c in env_chunks]

    # Autocorrelation on zero-mean onset envelope
    fps = float(sample_rate) / float(hop)
    centered = onset_norm - float(np.mean(onset_norm))
    if float(np.sum(centered**2)) <= EPS:
        return 0.0, 0.0, onset_export

    acf = np.correlate(centered, centered, mode="full")[len(centered) - 1 :]
    if acf[0] <= EPS:
        return 0.0, 0.0, onset_export
    acf = acf / acf[0]

    min_lag = max(1, int(round((60.0 / bpm_max) * fps)))
    max_lag = min(len(acf) - 1, int(round((60.0 / bpm_min) * fps)))
    if max_lag <= min_lag:
        return 0.0, 0.0, onset_export

    lags = np.arange(min_lag, max_lag + 1)
    candidate_bpms = 60.0 * fps / lags
    # Gentle log-normal tempo prior centered around 115 BPM to disambiguate half/double octaves
    prior = np.exp(-0.5 * (np.log2(candidate_bpms / 115.0) / 0.65) ** 2)
    scores = acf[lags] * prior

    best_idx = int(np.argmax(scores))
    best_lag = int(lags[best_idx])

    # Parabolic interpolation around best_lag for sub-frame BPM precision
    if 0 < best_lag < len(acf) - 1:
        y0, y1, y2 = acf[best_lag - 1], acf[best_lag], acf[best_lag + 1]
        denom = y0 - 2.0 * y1 + y2
        delta = 0.5 * (y0 - y2) / denom if abs(denom) > EPS else 0.0
        delta = float(np.clip(delta, -0.5, 0.5))
    else:
        delta = 0.0

    refined_lag = best_lag + delta
    bpm = 60.0 * fps / max(refined_lag, 1.0)
    confidence = float(np.clip(acf[best_lag], 0.0, 1.0))
    return round(float(bpm), 1), round(confidence, 3), onset_export


def apply_butterworth_filter(
    samples: np.ndarray,
    sample_rate: int,
    mode: FilterMode = "raw",
    cutoff: float = 1000.0,
    high_cutoff: float | None = None,
    order: int = 4,
) -> np.ndarray:
    """Apply zero-phase Butterworth SOS filter (raw, lowpass, highpass, bandpass)."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.size < 16 or mode == "raw" or sample_rate <= 0:
        return arr.copy()

    nyquist = 0.5 * float(sample_rate)
    low = float(np.clip(cutoff, 5.0, nyquist * 0.95))

    if mode == "lowpass":
        sos = butter(order, low / nyquist, btype="lowpass", output="sos")
    elif mode == "highpass":
        sos = butter(order, low / nyquist, btype="highpass", output="sos")
    elif mode == "bandpass":
        hi_val = high_cutoff if high_cutoff is not None else min(low * 4.0, nyquist * 0.92)
        hi = float(np.clip(hi_val, low + 10.0, nyquist * 0.96))
        if hi <= low:
            hi = min(low * 2.0, nyquist * 0.96)
        sos = butter(order, [low / nyquist, hi / nyquist], btype="bandpass", output="sos")
    else:
        raise ValueError(f"Unsupported filter mode: {mode}")

    filtered = sosfiltfilt(sos, arr.astype(np.float64))
    return np.nan_to_num(filtered, nan=0.0).astype(np.float32)


def compare_filtered_spectrum(
    samples: np.ndarray,
    sample_rate: int,
    mode: FilterMode = "lowpass",
    cutoff: float = 800.0,
    high_cutoff: float | None = None,
) -> dict[str, Any]:
    """Compare raw vs Butterworth-filtered spectrum bars and band energy distribution."""
    raw_freqs, raw_mag, raw_db = compute_fft(samples, sample_rate)
    raw_bars_hz, raw_bars_db = compute_log_spectrum_bars(raw_freqs, raw_db, num_bars=64)
    raw_bands = compute_band_energies(raw_freqs, raw_mag)

    filtered = apply_butterworth_filter(
        samples, sample_rate, mode=mode, cutoff=cutoff, high_cutoff=high_cutoff
    )
    flt_freqs, flt_mag, flt_db = compute_fft(filtered, sample_rate)
    _, flt_bars_db = compute_log_spectrum_bars(flt_freqs, flt_db, num_bars=64)
    flt_bands = compute_band_energies(flt_freqs, flt_mag)

    return {
        "mode": mode,
        "cutoff_hz": cutoff,
        "high_cutoff_hz": high_cutoff,
        "frequencies_hz": raw_bars_hz,
        "original_db": raw_bars_db,
        "filtered_db": flt_bars_db,
        "original_bands": [asdict(b) for b in raw_bands],
        "filtered_bands": [asdict(b) for b in flt_bands],
    }


def analyze_audio(
    samples: np.ndarray,
    sample_rate: int,
    max_fft_points: int = 256,
) -> DSPAnalysis:
    """Run the complete RagaPulse DSP pipeline on a mono audio signal."""
    arr = np.asarray(samples, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    duration = float(len(arr) / sample_rate) if sample_rate > 0 else 0.0
    is_silent = arr.size == 0 or float(np.max(np.abs(arr))) < 1e-6

    freqs, mag, mag_db = compute_fft(arr, sample_rate)
    bars_hz, bars_db = compute_log_spectrum_bars(freqs, mag_db, num_bars=64)
    bands = compute_band_energies(freqs, mag)
    centroid, rolloff = compute_spectral_centroid_and_rolloff(freqs, mag)
    zcr = compute_zero_crossing_rate(arr)
    rms_lvl, rms_db, peak_db, crest_db, dyn_range_db, envelope = compute_dynamics(arr, sample_rate)
    bpm, bpm_conf, onset_env = estimate_bpm_and_onsets(arr, sample_rate)
    spec_t, spec_f, spec_db = compute_spectrogram(arr, sample_rate)

    # Downsample raw FFT arrays for JSON payload convenience while keeping bars exact
    if len(freqs) > max_fft_points:
        indices = np.linspace(0, len(freqs) - 1, max_fft_points, dtype=int)
        fft_freqs_out = [round(float(freqs[i]), 2) for i in indices]
        fft_db_out = [round(float(mag_db[i]), 2) for i in indices]
    else:
        fft_freqs_out = [round(float(x), 2) for x in freqs]
        fft_db_out = [round(float(x), 2) for x in mag_db]

    return DSPAnalysis(
        sample_rate=int(sample_rate),
        duration=round(duration, 3),
        is_silent=is_silent,
        fft_freqs=fft_freqs_out,
        fft_magnitudes_db=fft_db_out,
        spectrum_bars_hz=bars_hz,
        spectrum_bars_db=bars_db,
        bands=bands,
        spectral_centroid_hz=centroid,
        spectral_rolloff_hz=rolloff,
        zero_crossing_rate=zcr,
        rms_level=rms_lvl,
        rms_db=rms_db,
        peak_db=peak_db,
        crest_factor_db=crest_db,
        dynamic_range_db=dyn_range_db,
        estimated_bpm=bpm,
        bpm_confidence=bpm_conf,
        onset_envelope=onset_env,
        waveform_envelope=envelope,
        spectrogram_times=spec_t,
        spectrogram_freqs=spec_f,
        spectrogram_db=spec_db,
    )
