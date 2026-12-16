"""Typer CLI entry point for RagaPulse audio DSP analyzer and visualizer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any

import typer
import uvicorn
from rich.console import Console

from ragapulse.audio_io import SUPPORTED_EXTENSIONS, generate_demo_samples, load_audio
from ragapulse.classifier import classify_track, query_ollama_insight
from ragapulse.desktop_app import launch_desktop_app
from ragapulse.dsp_engine import analyze_audio
from ragapulse.terminal_viz import render_batch_table, render_play_viz, render_track_report

app = typer.Typer(
    name="ragapulse",
    help="RagaPulse: Python DSP Audio Analyzer, Terminal Spectrum Visualizer & Web Studio.",
    no_args_is_help=True,
)
console = Console()


def _analyze_single_file(path: Path, use_ollama: bool = False) -> dict[str, Any]:
    audio = load_audio(path)
    analysis = analyze_audio(audio.samples, audio.sample_rate)
    profile = classify_track(analysis)
    if use_ollama:
        profile = query_ollama_insight(analysis, profile)
    return {
        "filename": audio.filename,
        "file_path": str(audio.file_path),
        "format": audio.format,
        "channels": audio.channels,
        "metadata": audio.metadata,
        "analysis": analysis.to_dict(),
        "profile": profile.to_dict(),
        "_audio": audio,
        "_analysis": analysis,
        "_profile": profile,
    }


def _collect_audio_files(folder: Path) -> list[Path]:
    return sorted(
        p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )


@app.command()
def analyze(
    target: Annotated[
        Path, typer.Argument(help="Path to an audio file or directory of audio files.")
    ],
    export_json: Annotated[
        Path | None,
        typer.Option("--export-json", "-o", help="Optional path to save full DSP analysis JSON."),
    ] = None,
    ollama: Annotated[
        bool,
        typer.Option("--ollama", help="Query local Ollama (localhost:11434) for sonic insight."),
    ] = False,
) -> None:
    """Analyze an audio file (or folder) and render a Rich DSP report."""
    if not target.exists():
        console.print(f"[bold red]Error:[/] Path not found: {target}")
        raise typer.Exit(code=1)

    files = _collect_audio_files(target) if target.is_dir() else [target]
    if not files:
        console.print(f"[yellow]No supported audio files found in {target}[/]")
        raise typer.Exit(code=1)

    exported: list[dict[str, Any]] = []
    for file_path in files:
        res = _analyze_single_file(file_path, use_ollama=ollama)
        render_track_report(console, res["_audio"], res["_analysis"], res["_profile"])
        exported.append(
            {
                k: v
                for k, v in res.items()
                if not k.startswith("_")
            }
        )

    if export_json is not None:
        payload: Any = exported[0] if len(exported) == 1 and target.is_file() else exported
        export_json.parent.mkdir(parents=True, exist_ok=True)
        export_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        console.print(f"[green]Exported JSON analysis -> {export_json}[/]")


@app.command()
def batch(
    folder: Annotated[Path, typer.Argument(help="Directory containing audio files to scan.")],
    sort_by: Annotated[
        str,
        typer.Option(
            "--sort-by",
            "-s",
            help="Sort column: bpm, centroid, brightness, bass, duration, filename.",
        ),
    ] = "bpm",
    output: Annotated[
        Path, typer.Option("--output", "-o", help="Path for batch JSON report.")
    ] = Path("analysis_report.json"),
    ollama: Annotated[
        bool,
        typer.Option("--ollama", help="Query local Ollama for each track (2s timeout fallback)."),
    ] = False,
) -> None:
    """Scan a folder of audio files, print a Rich summary table, and export JSON."""
    if not folder.exists() or not folder.is_dir():
        console.print(f"[bold red]Error:[/] Directory not found: {folder}")
        raise typer.Exit(code=1)

    files = _collect_audio_files(folder)
    if not files:
        console.print(f"[yellow]No supported audio files found in {folder}[/]")
        raise typer.Exit(code=1)

    results: list[dict[str, Any]] = []
    for file_path in files:
        res = _analyze_single_file(file_path, use_ollama=ollama)
        results.append({k: v for k, v in res.items() if not k.startswith("_")})

    render_batch_table(console, results, sort_by=sort_by)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    console.print(f"[green]Saved batch report ({len(results)} tracks) -> {output}[/]")


@app.command("play-viz")
def play_viz(
    file_path: Annotated[
        Path, typer.Argument(help="Audio file to visualize frame-by-frame.")
    ],
    duration: Annotated[
        float, typer.Option("--duration", "-d", help="Playback visualization window (s).")
    ] = 3.0,
    fps: Annotated[
        int, typer.Option("--fps", help="Frames per second for terminal visualizer.")
    ] = 12,
    headless: Annotated[
        bool,
        typer.Option(
            "--headless", help="Render non-interactive snapshot frames (for CI/automated runs)."
        ),
    ] = False,
) -> None:
    """Render frame-by-frame terminal spectrum bars synced to audio timestamps."""
    if not file_path.exists() or not file_path.is_file():
        console.print(f"[bold red]Error:[/] File not found: {file_path}")
        raise typer.Exit(code=1)

    audio = load_audio(file_path)
    frames = render_play_viz(console, audio, duration=duration, fps=fps, headless=headless)
    console.print(f"[dim]Rendered {frames} spectrum frames for {audio.filename}.[/]")


@app.command("generate-samples")
def generate_samples(
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", "-o", help="Directory for synthetic WAV test tracks."),
    ] = Path("samples"),
) -> None:
    """Generate the built-in synthetic multi-frequency test audio tracks."""
    paths = generate_demo_samples(output_dir)
    for p in paths:
        console.print(f"[green]Generated:[/] {p}")


@app.command()
def serve(
    host: Annotated[
        str, typer.Option("--host", help="Bind host for the FastAPI web studio.")
    ] = "127.0.0.1",
    port: Annotated[
        int, typer.Option("--port", help="Bind port for the FastAPI web studio.")
    ] = 8000,
) -> None:
    """Launch the RagaPulse interactive FastAPI + Canvas Web Studio."""
    console.print(f"[bold cyan]Starting RagaPulse Web Studio at http://{host}:{port}[/]")
    uvicorn.run("ragapulse.web_app:app", host=host, port=port, reload=False)


@app.command("app")
def desktop_app(
    host: Annotated[
        str, typer.Option("--host", help="Bind host for the embedded FastAPI backend.")
    ] = "127.0.0.1",
    port: Annotated[
        int, typer.Option("--port", help="Bind port (0 picks a free port automatically).")
    ] = 0,
    headless_check: Annotated[
        bool,
        typer.Option(
            "--headless-check",
            help="Start backend, verify HTTP 200 health endpoints, and exit without GUI.",
        ),
    ] = False,
) -> None:
    """Launch RagaPulse as a native Desktop Window via PyWebView."""
    launch_desktop_app(host=host, port=port, headless_check=headless_check)


def serve_entrypoint() -> None:
    """Console script entrypoint for `ragapulse-web`."""
    typer.run(serve)
