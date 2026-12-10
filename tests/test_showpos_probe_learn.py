# -*- coding: utf-8 -*-
"""Fakes para showpos-probe y showpos-learn."""

import numpy as np
from pathlib import Path
import cs2bot.main as main_mod
from typer.testing import CliRunner


def test_showpos_probe_help():
    runner = CliRunner()
    result = runner.invoke(main_mod.app, ["showpos-probe", "--help"])
    assert result.exit_code == 0
    assert "showpos-probe" in result.stdout.lower() or "showpos" in result.stdout.lower()


def test_showpos_learn_help():
    runner = CliRunner()
    result = runner.invoke(main_mod.app, ["showpos-learn", "--help"])
    assert result.exit_code == 0
    assert "showpos-learn" in result.stdout.lower() or "showpos" in result.stdout.lower()


def test_showpos_probe_no_templates(monkeypatch, tmp_path):
    # sin npz debe avisar cómo generar, sin esperar ventana (probe chequea npz antes)
    cfg_fake = type("C", (), {"showpos": type("S", (), {"template_path": str(tmp_path / "nope.npz"), "roi": [0,0,0.3,0.3], "hz": 5.0, "char_step": None})(), "experiment": type("E", (), {"output_dir": str(tmp_path)})()})()
    monkeypatch.setattr("cs2bot.main.load_config", lambda p=None: cfg_fake)
    runner = CliRunner()
    result = runner.invoke(main_mod.app, ["showpos-probe", "--seconds", "1", "--wait-s", "0"])
    out = (result.stdout + result.output + getattr(result, "stderr", "")) .lower()
    assert "plantillas" in out or "showpos-learn" in out or "falta" in out
    assert result.exit_code != 0


def test_showpos_learn_crea_npz(tmp_path):
    from cs2bot.vision.showpos import create_synthetic_templates
    tmp_npz = tmp_path / "glyphs.npz"
    create_synthetic_templates(out_path=tmp_npz)
    assert tmp_npz.exists()
    data = np.load(str(tmp_npz), allow_pickle=True)
    assert "chars" in data
    # utf-8
    assert data["chars"].dtype.kind in ("O", "U", "S")
