"""Rich-powered terminal DSP report, batch table, and animated spectrum visualizer."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from rich import box
from rich.columns import Columns
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from ragapulse.audio_io import AudioData
from ragapulse.classifier import AcousticProfile
from ragapulse.dsp_engine import (
    BandEnergy,
    DSPAnalysis,
    compute_fft,
    compute_log_spectrum_bars,
)

BLOCK_CHARS = " ▁▂▃▄▅▆▇█"


def _bar_meter(pct: float, width: int = 22, fill_style: str = "cyan") -> Text:
    """Create a colored horizontal bar meter for percentages in [0, 100]."""
    clamped = max(0.0, min(100.0, pct))
    filled = int(round((clamped / 100.0) * width))
    empty = width - filled
    txt = Text()
    txt.append("█" * filled, style=fill_style)
    txt.append("░" * empty, style="grey30")
    return txt


def _band_color(name: str) -> str:
    palette = {
        "Sub-Bass": "magenta",
        "Bass": "bright_blue",
        "Low-Mid": "cyan",
        "Mid/Vocals": "green",
        "Presence": "yellow",
        "Brilliance/Air": "bright_red",
    }
    return palette.get(name, "cyan")


def _render_spectrum_lines(
    bars_db: list[float],
    height: int = 8,
    min_db: float = -72.0,
    max_db: float = 0.0,
    peaks_db: list[float] | None = None,
) -> Text:
    """Render a multi-row colored Unicode block spectrum analyzer."""
    span = max(max_db - min_db, 1.0)
    levels = [max(0.0, min(1.0, (val - min_db) / span)) for val in bars_db]
    peak_rows = (
        [
            int(round(max(0.0, min(1.0, (val - min_db) / span)) * (height - 1)))
            for val in peaks_db
        ]
        if peaks_db is not None
        else None
    )

    out = Text()
    for row in range(height - 1, -1, -1):
        db_label = min_db + (row / max(height - 1, 1)) * span
        out.append(f"{db_label:5.0f} dB │", style="dim")
        for col, norm in enumerate(levels):
            scaled = norm * height
            frac = scaled - row
            ratio = col / max(len(levels) - 1, 1)
            if ratio < 0.28:
                color = "bright_magenta"
            elif ratio < 0.58:
                color = "bright_cyan"
            elif ratio < 0.82:
                color = "bright_green"
            else:
                color = "yellow"

            if frac >= 1.0:
                out.append("█", style=color)
            elif frac > 0.0:
                idx = min(len(BLOCK_CHARS) - 1, max(1, int(frac * (len(BLOCK_CHARS) - 1))))
                out.append(BLOCK_CHARS[idx], style=color)
            elif peak_rows is not None and peak_rows[col] == row:
                out.append("▔", style="bold white")
            else:
                out.append(" ")
        out.append("\n")

    axis_width = len(levels)
    out.append("         └" + "─" * axis_width + "\n", style="dim")
    labels = "          20Hz       100Hz       500Hz        2kHz        8kHz      20kHz"
    out.append(labels[: 10 + axis_width], style="dim")
    return out


def _render_waveform_strip(envelope: list[float], width: int = 64) -> Text:
    """Render a compact 1-line Unicode waveform envelope strip."""
    if not envelope:
        return Text("(empty waveform)", style="dim")
    arr = np.asarray(envelope, dtype=np.float64)
    chunks = np.array_split(arr, min(width, len(arr)))
    vals = [float(np.max(c)) for c in chunks]
    peak = max(max(vals), 1e-6)
    out = Text("Waveform │", style="dim")
    for v in vals:
        idx = min(len(BLOCK_CHARS) - 1, max(1, int((v / peak) * (len(BLOCK_CHARS) - 1))))
        out.append(BLOCK_CHARS[idx], style="bright_cyan")
    return out


def _build_metrics_panel(
    audio: AudioData, analysis: DSPAnalysis, profile: AcousticProfile
) -> Panel:
    """Build left-hand panel with core DSP telemetry and 0-100 acoustic scores."""
    table = Table(box=None, show_header=False, padding=(0, 1), expand=True)
    table.add_column("Metric", style="bold cyan", ratio=1)
    table.add_column("Value", style="white", justify="right", ratio=1)

    bpm_str = (
        f"{analysis.estimated_bpm:.1f} BPM (conf {analysis.bpm_confidence:.2f})"
        if analysis.estimated_bpm > 0
        else "N/A"
    )
    table.add_row("Estimated Tempo", bpm_str)
    table.add_row("Spectral Centroid", f"{analysis.spectral_centroid_hz:,.1f} Hz")
    table.add_row("Spectral Rolloff (85%)", f"{analysis.spectral_rolloff_hz:,.1f} Hz")
    table.add_row("Zero-Crossing Rate", f"{analysis.zero_crossing_rate:.4f}")
    table.add_row("RMS / Peak Level", f"{analysis.rms_db:.1f} / {analysis.peak_db:.1f} dBFS")
    table.add_row("Crest Factor", f"{analysis.crest_factor_db:.1f} dB")
    table.add_row("Dynamic Range", f"{analysis.dynamic_range_db:.1f} dB")

    scores = Table(box=None, show_header=False, padding=(0, 1), expand=True)
    scores.add_column("Score", style="bold", width=15)
    scores.add_column("Meter", width=20)
    scores.add_column("Val", justify="right", width=6)

    for label, val, style in (
        ("Brightness", profile.brightness_score, "yellow"),
        ("Bass Weight", profile.bass_weight, "magenta"),
        ("Rhythmic Drive", profile.rhythmic_drive, "green"),
    ):
        scores.add_row(label, _bar_meter(val, width=18, fill_style=style), f"{val:5.1f}")

    return Panel(
        Group(table, Text(""), scores),
        title="[bold white]DSP Telemetry & Acoustic Scores[/]",
        border_style="cyan",
    )


def _build_bands_panel(bands: list[BandEnergy]) -> Panel:
    """Build right-hand panel with 6-band frequency energy meters."""
    table = Table(box=None, show_header=True, header_style="bold dim", padding=(0, 1), expand=True)
    table.add_column("Band", style="bold", width=14)
    table.add_column("Range", style="dim", width=12)
    table.add_column("Energy", width=22)
    table.add_column("Share", justify="right", width=7)
    table.add_column("Level", justify="right", width=8)

    for b in bands:
        hi_str = f"{b.high_hz/1000:.0f}k" if b.high_hz >= 1000 else f"{b.high_hz:.0f}"
        lo_str = f"{b.low_hz/1000:.1f}k" if b.low_hz >= 1000 else f"{b.low_hz:.0f}"
        table.add_row(
            b.name,
            f"{lo_str}-{hi_str} Hz",
            _bar_meter(b.percentage, width=20, fill_style=_band_color(b.name)),
            f"{b.percentage:5.1f}%",
            f"{b.level_db:6.1f}dB",
        )

    return Panel(
        table,
        title="[bold white]6-Band Frequency Energy Split[/]",
        border_style="magenta",
    )


def render_track_report(
    console: Console,
    audio: AudioData,
    analysis: DSPAnalysis,
    profile: AcousticProfile,
) -> None:
    """Render the complete multi-panel Rich DSP report for a single audio track."""
    tag_pills = "  ".join(f"[black on cyan] {t} [/]" for t in profile.tags)
    meta_parts = [f"{k.title()}: {v}" for k, v in audio.metadata.items()]
    meta_line = f"\n[dim]{' | '.join(meta_parts)}[/]" if meta_parts else ""

    header_text = (
        f"[bold bright_white]{audio.filename}[/]  "
        f"[dim]({audio.format} · {audio.sample_rate:,} Hz · "
        f"{audio.channels}ch · {audio.duration:.2f}s)[/]\n"
        f"[bold yellow]Profile:[/] [white]{profile.primary_profile}[/]   {tag_pills}"
        f"{meta_line}"
    )
    console.print(
        Panel(header_text, title="[bold cyan]RagaPulse DSP Analyzer[/]", border_style="blue")
    )

    cols = Columns(
        [_build_metrics_panel(audio, analysis, profile), _build_bands_panel(analysis.bands)],
        equal=True,
        expand=True,
    )
    console.print(cols)

    spec_lines = _render_spectrum_lines(analysis.spectrum_bars_db, height=8)
    wave_strip = _render_waveform_strip(analysis.waveform_envelope, width=64)
    console.print(
        Panel(
            Group(spec_lines, Text(""), wave_strip),
            title="[bold white]Log-Frequency FFT Spectrum & Waveform Envelope[/]",
            border_style="green",
        )
    )

    insight = profile.llm_insight or profile.summary
    console.print(
        Panel(
            f"[white]{insight}[/]",
            title=f"[bold white]Acoustic Summary ({profile.source})[/]",
            border_style="dim",
        )
    )


def render_batch_table(
    console: Console,
    rows: list[dict[str, Any]],
    sort_by: str = "bpm",
) -> None:
    """Render a sortable Rich summary table for batch directory analysis."""
    sort_keys = {
        "filename": lambda r: r["filename"].lower(),
        "bpm": lambda r: r["analysis"]["estimated_bpm"],
        "centroid": lambda r: r["analysis"]["spectral_centroid_hz"],
        "brightness": lambda r: r["profile"]["brightness_score"],
        "bass": lambda r: r["profile"]["bass_weight"],
        "duration": lambda r: r["analysis"]["duration"],
    }
    key_fn = sort_keys.get(sort_by.lower(), sort_keys["bpm"])
    sorted_rows = sorted(rows, key=key_fn, reverse=(sort_by.lower() != "filename"))

    table = Table(
        title=f"RagaPulse Batch Analysis ({len(sorted_rows)} tracks, sorted by {sort_by})",
        box=box.ROUNDED,
        header_style="bold cyan",
    )
    table.add_column("Track", style="bold white")
    table.add_column("Dur", justify="right")
    table.add_column("BPM", justify="right", style="green")
    table.add_column("Centroid", justify="right", style="cyan")
    table.add_column("Bass", justify="right", style="magenta")
    table.add_column("Bright", justify="right", style="yellow")
    table.add_column("Profile", style="white")

    for r in sorted_rows:
        a = r["analysis"]
        p = r["profile"]
        bpm_str = f"{a['estimated_bpm']:.1f}" if a["estimated_bpm"] > 0 else "—"
        table.add_row(
            r["filename"],
            f"{a['duration']:.1f}s",
            bpm_str,
            f"{a['spectral_centroid_hz']:,.0f} Hz",
            f"{p['bass_weight']:.0f}",
            f"{p['brightness_score']:.0f}",
            p["primary_profile"],
        )
    console.print(table)


def render_play_viz(
    console: Console,
    audio: AudioData,
    duration: float = 3.0,
    fps: int = 12,
    headless: bool = False,
) -> int:
    """Render frame-by-frame terminal FFT spectrum bars synced to timestamps.

    Returns the number of rendered frames.
    """
    play_dur = min(max(0.2, duration), max(audio.duration, 0.2))
    total_frames = max(1, int(round(play_dur * fps)))
    win_samples = max(1024, min(4096, len(audio.samples)))
    peaks: list[float] = [-72.0] * 64

    def make_frame(frame_idx: int) -> Panel:
        t_sec = (frame_idx / max(total_frames, 1)) * play_dur
        start = min(int(t_sec * audio.sample_rate), max(0, len(audio.samples) - 1))
        end = min(len(audio.samples), start + win_samples)
        chunk = audio.samples[start:end]
        if len(chunk) < 64:
            chunk = np.pad(chunk, (0, 64 - len(chunk)))

        freqs, _, mag_db = compute_fft(chunk, audio.sample_rate, n_fft=2048)
        _, bars_db = compute_log_spectrum_bars(freqs, mag_db, num_bars=64)
        for i, val in enumerate(bars_db):
            peaks[i] = max(val, peaks[i] - 1.8)

        rms = float(np.sqrt(np.mean(chunk.astype(np.float64) ** 2)))
        rms_db = 20.0 * np.log10(max(rms, 1e-6))

        spec = _render_spectrum_lines(bars_db, height=8, peaks_db=peaks)
        progress_pct = ((frame_idx + 1) / total_frames) * 100.0
        header = Text()
        header.append(f"Track: {audio.filename}  ", style="bold white")
        header.append(f"t = {t_sec:5.2f}s / {audio.duration:5.2f}s  ", style="cyan")
        header.append(f"RMS: {rms_db:5.1f} dBFS  ", style="yellow")
        header.append(f"[{progress_pct:5.1f}%]", style="green")

        return Panel(
            Group(header, Text(""), spec),
            title="[bold cyan]RagaPulse Real-Time Spectrum Monitor[/]",
            border_style="cyan",
        )

    if headless:
        # Render first, middle, and final frames cleanly without ANSI cursor blocking
        sample_indices = sorted({0, total_frames // 2, total_frames - 1})
        for idx in sample_indices:
            console.print(make_frame(idx))
        return total_frames

    start_wall = time.perf_counter()
    with Live(make_frame(0), console=console, refresh_per_second=fps, transient=False) as live:
        for idx in range(total_frames):
            live.update(make_frame(idx))
            target_t = (idx + 1) / fps
            elapsed = time.perf_counter() - start_wall
            if target_t > elapsed:
                time.sleep(target_t - elapsed)

    return total_frames
