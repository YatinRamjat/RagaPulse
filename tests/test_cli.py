"""Smoke tests for the RagaPulse Typer/Rich CLI."""

import json
from pathlib import Path

from typer.testing import CliRunner

from ragapulse.cli import app

runner = CliRunner()


def test_cli_analyze_single_and_export(tmp_path: Path) -> None:
    """Verify `analyze` renders report and writes valid JSON when --export-json is set."""
    out_json = tmp_path / "single.json"
    result = runner.invoke(
        app,
        ["analyze", "samples/01_synth_arpeggio_128bpm.wav", "--export-json", str(out_json)],
    )
    assert result.exit_code == 0
    assert "RagaPulse DSP Analyzer" in result.stdout
    assert out_json.exists()
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["filename"] == "01_synth_arpeggio_128bpm.wav"
    assert data["analysis"]["estimated_bpm"] > 100.0


def test_cli_batch_and_play_viz_headless(tmp_path: Path) -> None:
    """Verify `batch` and `play-viz --headless` exit cleanly with code 0."""
    out_json = tmp_path / "batch.json"
    batch_res = runner.invoke(app, ["batch", "samples", "--output", str(out_json)])
    assert batch_res.exit_code == 0
    assert out_json.exists()
    rows = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(rows) >= 3

    viz_res = runner.invoke(
        app,
        ["play-viz", "samples/02_sub_bass_ambient_90bpm.wav", "--duration", "1.0", "--headless"],
    )
    assert viz_res.exit_code == 0
    assert "RagaPulse Real-Time Spectrum Monitor" in viz_res.stdout
