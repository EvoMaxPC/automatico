"""CLI detector con CliRunner sin ultralytics."""
from pathlib import Path
import cv2
import numpy as np
import yaml

from typer.testing import CliRunner
from cs2bot.main import app

runner = CliRunner()


def test_help_detector_train():
    result = runner.invoke(app, ["detector-train", "--help"])
    assert result.exit_code == 0
    assert "--data" in result.output
    assert "--model" in result.output


def test_help_detector_eval():
    result = runner.invoke(app, ["detector-eval", "--help"])
    assert result.exit_code == 0
    assert "--weights" in result.output


def test_help_detector_predict():
    result = runner.invoke(app, ["detector-predict", "--help"])
    assert result.exit_code == 0
    assert "--weights" in result.output


def test_help_detector_bench():
    result = runner.invoke(app, ["detector-bench", "--help"])
    assert result.exit_code == 0
    assert "--weights" in result.output


def test_detector_train_no_extra(tmp_path, monkeypatch):
    # forzar condición de falta de extra aunque esté instalado, parcheando find_spec
    import importlib.util

    orig_find = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None if name == "ultralytics" else orig_find(name))
    result = runner.invoke(app, ["detector-train", "--data", str(tmp_path / "nope.yaml")])
    assert result.exit_code == 1
    assert "Falta el extra de visión" in result.output
    assert "Traceback" not in result.output


def test_detector_eval_no_extra(tmp_path, monkeypatch):
    import importlib.util

    orig_find = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None if name == "ultralytics" else orig_find(name))
    result = runner.invoke(app, ["detector-eval", "--weights", str(tmp_path / "best.pt"), "--data", str(tmp_path / "data.yaml")])
    assert result.exit_code == 1
    assert "Falta el extra" in result.output
    assert "Traceback" not in result.output


def test_detector_predict_no_extra(tmp_path, monkeypatch):
    import importlib.util

    orig_find = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None if name == "ultralytics" else orig_find(name))
    result = runner.invoke(app, ["detector-predict", "--weights", str(tmp_path / "best.pt"), "--image", str(tmp_path / "a.jpg")])
    assert result.exit_code == 1
    assert "Falta el extra" in result.output


def test_detector_bench_no_extra(tmp_path, monkeypatch):
    import importlib.util

    orig_find = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None if name == "ultralytics" else orig_find(name))
    result = runner.invoke(app, ["detector-bench", "--weights", str(tmp_path / "best.pt")])
    assert result.exit_code == 1
    assert "Falta el extra" in result.output


def test_detector_train_invalid_dataset(tmp_path, monkeypatch):
    # Simular que ultralytics sí está instalado, pero preflight falla
    # Para ello, mockear importlib.util.find_spec para que no falle el _require_vision_extra
    # Pero los comandos sin ultralytics siempre fallan antes; necesitamos probar el caso donde extra sí existe pero dataset inválido
    # En este sandbox ultralytics no está, entonces no podemos probar preflight sin mockear
    # Haremos mock: parchear _require_vision_extra para no fallar
    from cs2bot import main as main_mod

    orig_require = main_mod._require_vision_extra
    monkeypatch.setattr(main_mod, "_require_vision_extra", lambda: None)

    # crear yaml inválido (sin train)
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text(yaml.safe_dump({"path": str(tmp_path), "train": "nope", "val": "nope2", "names": {0: "ct", 1: "t"}}), encoding="utf-8")
    result = runner.invoke(app, ["detector-train", "--data", str(bad_yaml), "--yes"])
    assert result.exit_code == 1
    assert "Errores" in result.output or "error" in result.output.lower()
    assert "Traceback" not in result.output

    monkeypatch.setattr(main_mod, "_require_vision_extra", orig_require)


def test_detector_predict_validation(tmp_path, monkeypatch):
    from cs2bot import main as main_mod

    orig_require = main_mod._require_vision_extra
    monkeypatch.setattr(main_mod, "_require_vision_extra", lambda: None)

    # crear dummy weights vacío
    w = tmp_path / "best.pt"
    w.write_text("dummy", encoding="utf-8")
    # sin imagen/dir debe fallar
    result = runner.invoke(app, ["detector-predict", "--weights", str(w)])
    assert result.exit_code == 1
    assert "Debes indicar" in result.output

    monkeypatch.setattr(main_mod, "_require_vision_extra", orig_require)

