"""Tests CLI help y label sin display."""
import tempfile
from pathlib import Path
import cv2
import numpy as np
from typer.testing import CliRunner
from cs2bot.main import app

runner = CliRunner()

def test_cli_help_contains_new_commands():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "collect-frames" in result.output
    assert "label" in result.output
    assert "dataset-stats" in result.output
    assert "dataset-prepare" in result.output

def test_cli_collect_help():
    result = runner.invoke(app, ["collect-frames", "--help"])
    assert result.exit_code == 0
    assert "--seconds" in result.output or "--interval" in result.output

def test_cli_label_help():
    result = runner.invoke(app, ["label", "--help"])
    assert result.exit_code == 0
    assert "--dir" in result.output

def test_cli_dataset_stats_help():
    result = runner.invoke(app, ["dataset-stats", "--help"])
    assert result.exit_code == 0
    assert "--src" in result.output

def test_cli_dataset_prepare_help():
    result = runner.invoke(app, ["dataset-prepare", "--help"])
    assert result.exit_code == 0
    assert "--val-fraction" in result.output or "--src" in result.output

def test_cli_label_no_display(tmp_path, monkeypatch):
    # Hacer el test independiente de la máquina: forzar _has_display=False sin abrir ventanas
    import cs2bot.labeling.gui as gui_mod

    monkeypatch.setattr(gui_mod, "_has_display", lambda: False)
    # crear dir con imágenes
    img = np.zeros((10,10,3), dtype=np.uint8)
    cv2.imwrite(str(tmp_path / "a.jpg"), img)
    result = runner.invoke(app, ["label", "--dir", str(tmp_path)])
    # debe fallar por no display, exit 1 sin traceback
    assert result.exit_code == 1
    assert "Traceback" not in result.output
    assert "no hay interfaz" in result.output.lower() or "display" in result.output.lower()

def test_cli_dataset_stats_validation_error(tmp_path):
    # crear imagen con label erróneo
    img = np.zeros((10,10,3), dtype=np.uint8)
    p = tmp_path / "sess"
    p.mkdir()
    cv2.imwrite(str(p / "a.jpg"), img)
    (p / "a.txt").write_text("0 1.5 0.5 0.2 0.2\n", encoding="utf-8")
    result = runner.invoke(app, ["dataset-stats", "--src", str(tmp_path)])
    assert result.exit_code == 1
    assert "a.txt" in result.output or "1:" in result.output
    assert "Traceback" not in result.output

def test_cli_check_still_works():
    result = runner.invoke(app, ["check", "--help"])
    assert result.exit_code == 0
    assert "check" in result.output.lower() or "--config" in result.output
