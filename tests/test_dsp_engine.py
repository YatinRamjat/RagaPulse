"""Unit tests for the core NumPy/SciPy DSP engine."""

from pathlib import Path

import numpy as np
import pytest

from ragapulse.audio_io import load_audio
from ragapulse.dsp_engine import (
    analyze_audio,
    apply_butterworth_filter,
    compare_filtered_spectrum,
    compute_band_energies,
    compute_fft,
    compute_spectrogram,
    estimate_bpm_and_onsets,
)


def test_fft_dual_tone_peak_accuracy() -> None:
    """Verify known 440 Hz + 1000 Hz sine waves peak within +/- 5 Hz in FFT."""
    sr = 44100
    t = np.linspace(0.0, 2.0, 2 * sr, endpoint=False)
    sig = 0.6 * np.sin(2 * np.pi * 440.0 * t) + 0.4 * np.sin(2 * np.pi * 1000.0 * t)

    freqs, mag, _ = compute_fft(sig, sr, n_fft=8192)
    low_band = (freqs >= 350.0) & (freqs <= 550.0)
    high_band = (freqs >= 850.0) & (freqs <= 1150.0)

    peak1 = float(freqs[low_band][np.argmax(mag[low_band])])
    peak2 = float(freqs[high_band][np.argmax(mag[high_band])])

    assert abs(peak1 - 440.0) <= 5.0
    assert abs(peak2 - 1000.0) <= 5.0


def test_128_bpm_sample_estimation() -> None:
    """Verify BPM estimation on 01_synth_arpeggio_128bpm.wav is accurate within tolerance."""
    sample_path = Path("samples/01_synth_arpeggio_128bpm.wav")
    audio = load_audio(sample_path)
    bpm, confidence, onset_env = estimate_bpm_and_onsets(audio.samples, audio.sample_rate)

    assert confidence > 0.2
    assert len(onset_env) > 0
    assert abs(bpm - 128.0) <= 3.0


def test_spectrogram_and_spectral_temporal_metrics() -> None:
    """Verify STFT spectrogram dimensions, centroid/rolloff/ZCR, and crest factor."""
    sr = 44100
    t = np.linspace(0.0, 3.0, 3 * sr, endpoint=False)
    # 1 kHz pure tone modulated softly
    sig = (0.5 * np.sin(2 * np.pi * 1000.0 * t)).astype(np.float32)

    times, freqs, mat = compute_spectrogram(sig, sr, max_time_frames=60, max_freq_bins=32)
    assert len(times) == 60
    assert len(freqs) > 10
    assert len(mat) == len(freqs)
    assert len(mat[0]) == len(times)
    assert times == sorted(times)
    assert freqs == sorted(freqs)
    assert all(np.isfinite(val) for row in mat for val in row)

    analysis = analyze_audio(sig, sr)
    assert analysis.spectral_centroid_hz == pytest.approx(1000.0, abs=30.0)
    assert analysis.spectral_rolloff_hz == pytest.approx(1000.0, abs=50.0)
    # 1000 Hz sine crosses zero 2000 times/sec -> ZCR ~ 2000 / 44100 = 0.04535
    assert analysis.zero_crossing_rate == pytest.approx(2000.0 / sr, abs=0.005)
    # Sine wave crest factor is 20*log10(sqrt(2)) ~= 3.01 dB
    assert analysis.crest_factor_db == pytest.approx(3.01, abs=0.3)
    assert len(analysis.waveform_envelope) > 0


def test_band_energies_sum_and_filter_attenuation() -> None:
    """Verify 6-band energy percentages sum to ~100% and Butterworth filters attenuate."""
    sr = 44100
    t = np.linspace(0.0, 2.0, 2 * sr, endpoint=False)
    sig = (0.5 * np.sin(2 * np.pi * 100.0 * t) + 0.5 * np.sin(2 * np.pi * 4000.0 * t)).astype(
        np.float32
    )

    freqs, mag, _ = compute_fft(sig, sr)
    bands = compute_band_energies(freqs, mag)
    assert len(bands) == 6
    total_pct = sum(b.percentage for b in bands)
    assert total_pct == pytest.approx(100.0, abs=0.2)

    band_map = {b.name: b.percentage for b in bands}
    assert band_map["Bass"] > 40.0
    assert band_map["Presence"] > 40.0

    # Low-pass at 500 Hz must strongly attenuate the 4000 Hz tone
    lp = apply_butterworth_filter(sig, sr, mode="lowpass", cutoff=500.0)
    lp_freqs, lp_mag, _ = compute_fft(lp, sr)
    mask_100 = (lp_freqs >= 80.0) & (lp_freqs <= 120.0)
    mask_4k = (lp_freqs >= 3800.0) & (lp_freqs <= 4200.0)
    assert float(np.max(lp_mag[mask_100])) > 10.0 * float(np.max(lp_mag[mask_4k]))

    # High-pass at 1000 Hz must strongly attenuate the 100 Hz tone
    hp = apply_butterworth_filter(sig, sr, mode="highpass", cutoff=1000.0)
    hp_freqs, hp_mag, _ = compute_fft(hp, sr)
    assert float(np.max(hp_mag[mask_4k])) > 10.0 * float(np.max(hp_mag[mask_100]))

    # Band-pass around 800-1500 Hz should attenuate both 100 Hz and 4000 Hz
    bp = apply_butterworth_filter(sig, sr, mode="bandpass", cutoff=800.0, high_cutoff=1500.0)
    assert float(np.sqrt(np.mean(bp**2))) < 0.1 * float(np.sqrt(np.mean(sig**2)))

    cmp_data = compare_filtered_spectrum(sig, sr, mode="lowpass", cutoff=500.0)
    assert len(cmp_data["frequencies_hz"]) == 64
    assert len(cmp_data["original_db"]) == 64
    assert len(cmp_data["filtered_db"]) == 64


def test_edge_cases_silent_short_and_nans() -> None:
    """Verify silent audio, short buffers, and NaN inputs produce clean, finite outputs."""
    sr = 44100
    silent = np.zeros(sr, dtype=np.float32)
    res_silent = analyze_audio(silent, sr)
    assert res_silent.is_silent is True
    assert res_silent.spectral_centroid_hz == 0.0
    assert res_silent.estimated_bpm == 0.0
    assert sum(b.percentage for b in res_silent.bands) == 0.0

    short_buf = np.array([0.1, -0.2, 0.3, np.nan, 0.05], dtype=np.float32)
    res_short = analyze_audio(short_buf, sr)
    assert res_short.is_silent is False
    assert not np.isnan(res_short.spectral_centroid_hz)
    assert not np.isnan(res_short.rms_db)
    assert all(np.isfinite(x) for x in res_short.spectrum_bars_db)
