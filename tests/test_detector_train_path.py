"""Tests 6B-PATH: detector-train resuelve project a absoluta y no duplica ruta."""
from pathlib import Path
import sys
import types

import cv2
import numpy as np
import yaml
from typer.testing import CliRunner

from cs2bot.main import app
from cs2bot.dataset.prepare import prepare_dataset

runner = CliRunner()


def _make_valid_dataset(tmp_path: Path) -> Path:
    """Crea dataset válido con 120 imágenes para que preflight no falle por <100."""
    src = tmp_path / "src"
    for sess_idx in range(2):
        sess = src / f"20240101_12000{sess_idx}"
        sess.mkdir(parents=True, exist_ok=True)
        for i in range(60):
            img = np.zeros((640, 640, 3), dtype=np.uint8)
            cv2.imwrite(str(sess / f"frame_{i:06d}.jpg"), img)
            # alternar ct/t
            (sess / f"frame_{i:06d}.txt").write_text(
                "0 0.5 0.5 0.2 0.2\n" if i % 2 == 0 else "1 0.5 0.5 0.2 0.2\n", encoding="utf-8"
            )
    out = tmp_path / "dataset"
    res = prepare_dataset(src, out, val_fraction=0.2, block_size=20, seed=0)
    assert res["created"]
    return out / "dataset.yaml"


def test_detector_train_project_relative_becomes_absolute(tmp_path, monkeypatch):
    yaml_path = _make_valid_dataset(tmp_path)

    # Mock vision extra ok
    from cs2bot import main as main_mod

    monkeypatch.setattr(main_mod, "_require_vision_extra", lambda: None)
    # Mock _resolve_device to return cpu to also test CPU warning
    monkeypatch.setattr(main_mod, "_resolve_device", lambda d: "cpu")
    # Mock is_cs2_running to False
    monkeypatch.setattr("cs2bot.safety.is_cs2_running", lambda *a, **k: False)

    captured = {}

    class FakeTrainer:
        def __init__(self, save_dir):
            self.save_dir = save_dir

    class FakeYOLO:
        def __init__(self, model):
            self.model = model
            self.trainer = None

        def train(self, **kwargs):
            captured["kwargs"] = kwargs
            project = kwargs.get("project")
            name = kwargs.get("name")
            # Verificar que project es absoluta
            captured["project"] = project
            # Simular creación de save_dir y best.pt
            save_dir = Path(project) / name
            save_dir.mkdir(parents=True, exist_ok=True)
            weights = save_dir / "weights"
            weights.mkdir(parents=True, exist_ok=True)
            (weights / "best.pt").write_text("dummy", encoding="utf-8")
            self.trainer = FakeTrainer(str(save_dir))
            return types.SimpleNamespace(save_dir=str(save_dir))

    # Inyectar fake ultralytics
    fake_ultralytics = types.ModuleType("ultralytics")
    fake_ultralytics.YOLO = FakeYOLO
    monkeypatch.setitem(sys.modules, "ultralytics", fake_ultralytics)

    # Ejecutar con project relativo (caso del bug Windows runs\detect)
    # Usamos Path relativo
    project_rel = Path("runs/detect")
    result = runner.invoke(
        app,
        [
            "detector-train",
            "--data",
            str(yaml_path),
            "--project",
            str(project_rel),
            "--name",
            "humo",
            "--epochs",
            "1",
            "--batch",
            "2",
            "--yes",
        ],
    )
    assert result.exit_code == 0, f"exit {result.exit_code}: {result.output}"
    # project pasado a YOLO.train debe ser absoluta
    assert "project" in captured["kwargs"]
    proj_passed = captured["kwargs"]["project"]
    assert Path(proj_passed).is_absolute(), f"project no es absoluto: {proj_passed}"
    # No debe aparecer duplicada runs/detect/runs/detect ni con / ni \
    out = result.output
    assert "runs/detect/runs/detect" not in out
    assert "runs\\detect\\runs\\detect" not in out
    assert "runs/detect\\runs\\detect" not in out
    # Debe imprimir ruta real de Guardado en y best.pt
    assert "Guardado en:" in out
    assert "best.pt" in out
    # Verificar que best.pt existe y es dentro de project_abs/humo
    # El save_dir impreso debe ser absoluta
    # Buscar línea Guardado en
    for line in out.splitlines():
        if "Guardado en:" in line:
            save_dir_str = line.split("Guardado en:")[1].strip()
            assert Path(save_dir_str).is_absolute()
            assert "humo" in save_dir_str
            # No duplicada
            assert save_dir_str.count("runs") <= 2  # runs/detect/humo contiene 2 ocurrencias max? pero no duplicada
            break
    else:
        assert False, "No se encontró 'Guardado en:'"
    # Verificar que best.pt verificado existe
    assert "verificado" in out.lower() or "best.pt:" in out
    # Asegurar que el archivo realmente existe en disco
    # El fake creó en Path(proj_passed)/humo/weights/best.pt
    expected_best = Path(proj_passed) / "humo" / "weights" / "best.pt"
    assert expected_best.exists(), f"best.pt no existe en {expected_best}"


def test_detector_train_cpu_warning_shows_device(tmp_path, monkeypatch):
    yaml_path = _make_valid_dataset(tmp_path)
    from cs2bot import main as main_mod

    monkeypatch.setattr(main_mod, "_require_vision_extra", lambda: None)
    monkeypatch.setattr(main_mod, "_resolve_device", lambda d: "cpu")
    monkeypatch.setattr("cs2bot.safety.is_cs2_running", lambda *a, **k: False)

    class FakeTrainer:
        def __init__(self, save_dir):
            self.save_dir = save_dir

    class FakeYOLO:
        def __init__(self, model):
            self.model = model
            self.trainer = FakeTrainer(str(tmp_path / "runs/detect/humo"))

        def train(self, **kwargs):
            project = kwargs.get("project")
            name = kwargs.get("name")
            save_dir = Path(project) / name
            save_dir.mkdir(parents=True, exist_ok=True)
            (save_dir / "weights").mkdir(parents=True, exist_ok=True)
            (save_dir / "weights" / "best.pt").write_text("dummy", encoding="utf-8")
            self.trainer = FakeTrainer(str(save_dir))
            return types.SimpleNamespace(save_dir=str(save_dir))

    fake_ultralytics = types.ModuleType("ultralytics")
    fake_ultralytics.YOLO = FakeYOLO
    monkeypatch.setitem(sys.modules, "ultralytics", fake_ultralytics)

    result = runner.invoke(
        app,
        ["detector-train", "--data", str(yaml_path), "--project", str(tmp_path / "runs/detect"), "--name", "cs2bot", "--epochs", "1", "--yes"],
    )
    assert result.exit_code == 0, result.output
    out = result.output.lower()
    # No debe contener "muy lento" (viejo mensaje)
    assert "muy lento" not in out
    # Debe decir que CPU es más lento que GPU y mostrar dispositivo
    assert "más lento que en gpu" in out or "mas lento que en gpu" in out
    assert "cpu" in out
    # Debe mostrar dispositivo detectado
    assert "dispositivo" in out


def test_detector_evalu_bench_still_work(tmp_path):
    """Revisión pedida: detector-eval y bench sin defaults runs/detect siguen funcionando."""
    # Verificar que no tienen defaults hardcodeados a runs/detect que se romperían con fix
    from cs2bot.main import app as _app
    import typer

    # Usar invoke --help para verificar que no tienen default runs/detect oculto
    r_eval = runner.invoke(_app, ["detector-eval", "--help"])
    assert r_eval.exit_code == 0
    # No deben tener --project en eval/bench (solo train)
    assert "--project" not in r_eval.output

    r_bench = runner.invoke(_app, ["detector-bench", "--help"])
    assert r_bench.exit_code == 0
    assert "--project" not in r_bench.output
