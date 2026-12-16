"""Rule-based acoustic profiler and optional local Ollama LLM summary hook."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any

import httpx

from ragapulse.dsp_engine import DSPAnalysis


@dataclass(slots=True)
class AcousticProfile:
    """Human-readable acoustic classification and normalized feature scores."""

    primary_profile: str
    tags: list[str]
    brightness_score: float  # 0-100
    bass_weight: float  # 0-100
    rhythmic_drive: float  # 0-100
    summary: str
    llm_insight: str | None = None
    source: str = "heuristic"

    def to_dict(self) -> dict[str, Any]:
        """Serialize acoustic profile to a JSON-ready dictionary."""
        return asdict(self)


def _clamp_score(value: float) -> float:
    return round(float(max(0.0, min(100.0, value))), 1)


def classify_track(analysis: DSPAnalysis) -> AcousticProfile:
    """Build deterministic acoustic profile, tags, and 0-100 scores from DSPAnalysis."""
    if analysis.is_silent:
        return AcousticProfile(
            primary_profile="Silent / Minimal Signal",
            tags=["Silent", "Zero Energy"],
            brightness_score=0.0,
            bass_weight=0.0,
            rhythmic_drive=0.0,
            summary="Signal contains negligible acoustic energy (below -120 dBFS threshold).",
        )

    band_map = {b.name: b.percentage for b in analysis.bands}
    sub_bass = band_map.get("Sub-Bass", 0.0)
    bass = band_map.get("Bass", 0.0)
    low_mid = band_map.get("Low-Mid", 0.0)
    mid_vocals = band_map.get("Mid/Vocals", 0.0)
    presence = band_map.get("Presence", 0.0)
    brilliance = band_map.get("Brilliance/Air", 0.0)

    # 0-100 Brightness: combines centroid (up to ~6 kHz) and upper-band energy share
    centroid_norm = min(100.0, (analysis.spectral_centroid_hz / 4500.0) * 100.0)
    upper_energy = presence + brilliance
    brightness_score = _clamp_score(0.55 * centroid_norm + 0.45 * min(100.0, upper_energy * 2.2))

    # 0-100 Bass Weight: Sub-Bass + Bass concentration
    bass_weight = _clamp_score(sub_bass * 1.45 + bass * 1.15)

    # 0-100 Rhythmic Drive: onset confidence + transient crest factor + tempo factor
    tempo_factor = min(1.0, analysis.estimated_bpm / 135.0) if analysis.estimated_bpm > 0 else 0.0
    crest_norm = min(1.0, analysis.crest_factor_db / 18.0)
    rhythmic_drive = _clamp_score(
        (0.50 * analysis.bpm_confidence + 0.30 * crest_norm + 0.20 * tempo_factor) * 100.0
    )

    tags: list[str] = []
    if analysis.estimated_bpm >= 40.0 and analysis.bpm_confidence >= 0.2:
        tags.append(f"{round(analysis.estimated_bpm)} BPM")

    if bass_weight >= 55.0:
        tags.append("Sub-Bass Heavy" if sub_bass >= 22.0 else "Warm Low-End")
    if brightness_score >= 60.0:
        tags.append("Bright & Airy")
    elif brightness_score <= 25.0:
        tags.append("Warm & Dark")
    if rhythmic_drive >= 60.0:
        tags.append("Punchy Transients")
    if mid_vocals >= 32.0:
        tags.append("Midrange Forward")
    if analysis.zero_crossing_rate >= 0.12:
        tags.append("Crisp Percussive / High ZCR")
    if analysis.crest_factor_db >= 14.0:
        tags.append("Wide Dynamic Headroom")

    # Determine primary archetype
    if (
        brightness_score >= 55.0
        and analysis.spectral_rolloff_hz >= 6500.0
        and analysis.bpm_confidence < 0.35
    ):
        primary = "Wide-Band Diagnostic"
    elif bass_weight >= 55.0 and rhythmic_drive < 58.0:
        primary = "Warm Sub-Bass Groove"
    elif rhythmic_drive >= 52.0 or (
        analysis.estimated_bpm >= 105.0 and analysis.bpm_confidence >= 0.25
    ):
        primary = "High-Energy Percussive"
    elif mid_vocals + presence >= 45.0 or brightness_score >= 48.0:
        primary = "Bright Melodic/Vocal"
    elif low_mid + bass >= 50.0:
        primary = "Warm Sub-Bass Groove"
    else:
        primary = "Balanced Acoustic Profile"

    if not tags:
        tags.append("Balanced Spectrum")

    summary = (
        f"{primary} track centered around {analysis.spectral_centroid_hz:.0f} Hz "
        f"(rolloff {analysis.spectral_rolloff_hz:.0f} Hz) with "
        f"{bass_weight:.0f}/100 bass weight and {rhythmic_drive:.0f}/100 rhythmic drive."
    )

    return AcousticProfile(
        primary_profile=primary,
        tags=tags[:6],
        brightness_score=brightness_score,
        bass_weight=bass_weight,
        rhythmic_drive=rhythmic_drive,
        summary=summary,
    )


def query_ollama_insight(
    analysis: DSPAnalysis,
    profile: AcousticProfile,
    model: str = "llama3.2",
    endpoint: str = "http://localhost:11434/api/generate",
    timeout: float = 2.0,
) -> AcousticProfile:
    """Optionally enrich an AcousticProfile via local Ollama API (2s timeout, safe fallback)."""
    prompt = (
        "You are an audio mastering engineer. In 2 concise sentences, describe the sonic "
        "character of an audio track with these measured DSP metrics:\n"
        f"- Primary Archetype: {profile.primary_profile}\n"
        f"- Estimated Tempo: {analysis.estimated_bpm} BPM (conf {analysis.bpm_confidence})\n"
        f"- Spectral Centroid: {analysis.spectral_centroid_hz} Hz, "
        f"Rolloff: {analysis.spectral_rolloff_hz} Hz\n"
        f"- Crest Factor: {analysis.crest_factor_db} dB, ZCR: {analysis.zero_crossing_rate}\n"
        f"- Brightness: {profile.brightness_score}/100, Bass Weight: {profile.bass_weight}/100\n"
    )
    payload = {"model": model, "prompt": prompt, "stream": False}

    try:
        resp = httpx.post(endpoint, json=payload, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        text = str(data.get("response", "")).strip()
        if text:
            return AcousticProfile(
                primary_profile=profile.primary_profile,
                tags=profile.tags,
                brightness_score=profile.brightness_score,
                bass_weight=profile.bass_weight,
                rhythmic_drive=profile.rhythmic_drive,
                summary=profile.summary,
                llm_insight=text,
                source=f"ollama:{model}",
            )
    except (httpx.HTTPError, json.JSONDecodeError, ValueError, OSError):
        pass

    return AcousticProfile(
        primary_profile=profile.primary_profile,
        tags=profile.tags,
        brightness_score=profile.brightness_score,
        bass_weight=profile.bass_weight,
        rhythmic_drive=profile.rhythmic_drive,
        summary=profile.summary,
        llm_insight="Local Ollama server unavailable; using built-in DSP heuristic profile.",
        source="heuristic-fallback",
    )
