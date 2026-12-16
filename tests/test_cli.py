"""End-to-end tests for the RagaPulse Typer/Rich CLI and Desktop headless startup."""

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


def test_cli_batch_play_viz_and_generate_samples(tmp_path: Path) -> None:
    """Verify `batch`, `play-viz --headless`, and `generate-samples` exit cleanly."""
    gen_dir = tmp_path / "gen_samples"
    gen_res = runner.invoke(app, ["generate-samples", "--output-dir", str(gen_dir)])
    assert gen_res.exit_code == 0
    assert (gen_dir / "01_synth_arpeggio_128bpm.wav").is_file()
    assert (gen_dir / "02_sub_bass_ambient_90bpm.wav").is_file()
    assert (gen_dir / "03_frequency_sweep_chirp.wav").is_file()

    out_json = tmp_path / "batch.json"
    batch_res = runner.invoke(
        app, ["batch", str(gen_dir), "--sort-by", "centroid", "--output", str(out_json)]
    )
    assert batch_res.exit_code == 0
    assert out_json.exists()
    rows = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(rows) == 3

    viz_res = runner.invoke(
        app,
        [
            "play-viz",
            str(gen_dir / "02_sub_bass_ambient_90bpm.wav"),
            "--duration",
            "1.0",
            "--headless",
        ],
    )
    assert viz_res.exit_code == 0
    assert "RagaPulse Real-Time Spectrum Monitor" in viz_res.stdout


def test_cli_app_headless_check() -> None:
    """Verify `app --headless-check` boots FastAPI, verifies HTTP 200, and exits cleanly."""
    res = runner.invoke(app, ["app", "--headless-check"])
    assert res.exit_code == 0
    assert "RagaPulse Desktop backend verified" in res.stdout
