"""Unit tests for acoustic track classification and Ollama integration/fallback."""

from pathlib import Path

import httpx
import numpy as np
import pytest

from ragapulse.audio_io import load_audio
from ragapulse.classifier import classify_track, query_ollama_insight
from ragapulse.dsp_engine import analyze_audio


def test_classifier_profiles_on_samples() -> None:
    """Verify classifier differentiates 128 BPM synth vs sub-bass ambient vs chirp."""
    arp = load_audio(Path("samples/01_synth_arpeggio_128bpm.wav"))
    arp_prof = classify_track(analyze_audio(arp.samples, arp.sample_rate))
    assert 0.0 <= arp_prof.brightness_score <= 100.0
    assert 0.0 <= arp_prof.bass_weight <= 100.0
    assert 0.0 <= arp_prof.rhythmic_drive <= 100.0
    assert len(arp_prof.tags) >= 1

    sub = load_audio(Path("samples/02_sub_bass_ambient_90bpm.wav"))
    sub_prof = classify_track(analyze_audio(sub.samples, sub.sample_rate))
    assert sub_prof.bass_weight > arp_prof.bass_weight or sub_prof.bass_weight >= 45.0

    chirp = load_audio(Path("samples/03_frequency_sweep_chirp.wav"))
    chirp_prof = classify_track(analyze_audio(chirp.samples, chirp.sample_rate))
    assert chirp_prof.brightness_score > sub_prof.brightness_score


def test_classifier_silent_and_ollama_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify silent track handling, Ollama offline fallback, and Ollama success path."""
    sr = 44100
    silent_analysis = analyze_audio(np.zeros(sr, dtype=np.float32), sr)
    profile = classify_track(silent_analysis)
    assert profile.primary_profile == "Silent / Minimal Signal"
    assert profile.brightness_score == 0.0

    # Offline Ollama connection fallback
    fallback = query_ollama_insight(
        silent_analysis,
        profile,
        endpoint="http://127.0.0.1:19999/api/generate",
        timeout=0.3,
    )
    assert fallback.source == "heuristic-fallback"
    assert fallback.llm_insight is not None
    assert "unavailable" in fallback.llm_insight.lower()

    # Mocked Ollama success path
    class _MockResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, str]:
            return {"response": "Clean silent noise floor with ample headroom."}

    monkeypatch.setattr(httpx, "post", lambda *args, **kwargs: _MockResp())
    enriched = query_ollama_insight(silent_analysis, profile, model="llama3.2")
    assert enriched.source == "ollama:llama3.2"
    assert enriched.llm_insight == "Clean silent noise floor with ample headroom."
