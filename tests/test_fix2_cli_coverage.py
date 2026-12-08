"""Tests para 4-FIX2: cobertura CLI y bug capture-snap."""

import sys
import types
from pathlib import Path

import cv2
import numpy as np
from typer.testing import CliRunner

from cs2bot.main import app

runner = CliRunner()


def test_capture_snap_saves_numbered_files(tmp_path, monkeypatch):
    """capture-snap debe guardar N archivos con nombres numerados sin NameError."""
    # Mock safety
    monkeypatch.setattr("cs2bot.main.assert_safe_environment", lambda cfg: None)
    monkeypatch.setattr("cs2bot.safety.is_cs2_running", lambda *a, **k: False)

    # Mock ScreenCapture
    class FakeCapture:
        def __init__(self, cfg):
            self.cfg = cfg
            self.count = 0

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def close(self):
            pass

        def grab(self):
            self.count += 1
            # return small frame matching config width/height
            return np.zeros((10, 10, 3), dtype=np.uint8)

    monkeypatch.setattr("cs2bot.capture.screen.ScreenCapture", FakeCapture)
    monkeypatch.setattr("cs2bot.main.ScreenCapture", FakeCapture, raising=False)

    out_dir = tmp_path / "snap_test"
    result = runner.invoke(
        app,
        ["capture-snap", "--count", "3", "--interval", "0", "--out-dir", str(out_dir)],
    )
    assert result.exit_code == 0, f"exit {result.exit_code}: {result.output}\n{result.exception}"
    assert "Traceback" not in result.output
    # verificar 3 archivos numerados
    expected = [f"frame_{i:06d}.png" for i in range(1, 4)]
    for name in expected:
        p = out_dir / name
        assert p.exists(), f"falta {p}, output: {result.output}"
        assert p.stat().st_size > 0
    # verificar que no se crearon con nombres extra
    files = list(out_dir.glob("*.png"))
    assert len(files) == 3


def test_capture_snap_bug_would_fail_without_fix(monkeypatch):
    """Documenta que con el bug capture_snap fallaba con NameError crouch_key."""
    # Este test verifica que el código actual NO contiene el bug
    # Leemos el fuente y aseguramos que capture_snap no menciona crouch_key
    src = Path("src/cs2bot/main.py").read_text(encoding="utf-8")
    # Extraer función capture_snap
    # buscar entre def capture_snap y el siguiente @app.command
    import re

    m = re.search(r"def capture_snap.*?@app\.command", src, re.DOTALL)
    assert m is not None
    block = m.group(0)
    assert "crouch_key" not in block, "capture_snap aún contiene crouch_key (bug no arreglado)"
    assert "effective_crouch" not in block


def test_capture_bench_mocked(tmp_path, monkeypatch):
    """capture-bench debe correr sin pantalla real."""
    monkeypatch.setattr("cs2bot.main.assert_safe_environment", lambda cfg: None)
    monkeypatch.setattr("cs2bot.safety.is_cs2_running", lambda *a, **k: False)

    class FakeCapture:
        def __init__(self, cfg):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def close(self):
            pass

        def grab(self):
            return np.zeros((10, 10, 3), dtype=np.uint8)

        @property
        def monitor_size(self):
            return (1920, 1080)

    monkeypatch.setattr("cs2bot.capture.screen.ScreenCapture", FakeCapture)
    # also patch import path inside main (it does from cs2bot.capture.screen import ScreenCapture)
    # CliRunner will use the patched class

    # Mock time to speed up? capture-bench usa time.perf_counter y limiter
    # Podemos dejarlo correr con seconds 0.1 para que sea rápido
    result = runner.invoke(
        app,
        ["capture-bench", "--seconds", "0.2"],
    )
    assert result.exit_code == 0, f"exit {result.exit_code}: {result.output}"
    assert "FPS" in result.output or "Resultados" in result.output
    assert "Traceback" not in result.output


def test_detector_bench_mocked(tmp_path, monkeypatch):
    """detector-bench con modelo falso debe correr sin GPU."""
    # crear dummy weights
    weights = tmp_path / "best.pt"
    weights.write_text("dummy", encoding="utf-8")

    monkeypatch.setattr("cs2bot.main.assert_safe_environment", lambda cfg: None)
    monkeypatch.setattr("cs2bot.main._require_vision_extra", lambda: None)
    monkeypatch.setattr("cs2bot.safety.is_cs2_running", lambda *a, **k: False)

    # Mock load_config to avoid needing real config
    from cs2bot.config import load_config

    real_load = load_config
    cfg = real_load()
    monkeypatch.setattr("cs2bot.main.load_config", lambda *a, **k: cfg)
    # Need also patch where detector_bench imports load_config inside function:
    # it does from cs2bot.config import load_config inside => we need to patch that module
    monkeypatch.setattr("cs2bot.config.load_config", lambda *a, **k: cfg)

    class FakeCapture:
        def __init__(self, cfg):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def close(self):
            pass

        def grab(self):
            return np.zeros((640, 640, 3), dtype=np.uint8)

    monkeypatch.setattr("cs2bot.capture.screen.ScreenCapture", FakeCapture)

    class FakeBackend:
        def __init__(self, *a, **k):
            pass

        def predict(self, frame):
            from cs2bot.vision.detector import Detection

            return [Detection(cls=0, name="ct", conf=0.9, x1=10, y1=10, x2=50, y2=50)]

    monkeypatch.setattr("cs2bot.vision.detector.UltralyticsBackend", FakeBackend)
    # also patch where main imports it: from cs2bot.vision.detector import UltralyticsBackend
    monkeypatch.setattr("cs2bot.main.UltralyticsBackend", FakeBackend, raising=False)

    # Mock EmergencyStop
    class FakeEmergency:
        def __init__(self, *a, **k):
            self.triggered = False

        def start(self):
            pass

        def stop(self):
            pass

        def wait(self, timeout=None):
            return False

    monkeypatch.setattr("cs2bot.control.emergency.EmergencyStop", FakeEmergency)

    result = runner.invoke(
        app,
        ["detector-bench", "--weights", str(weights), "--seconds", "0.2"],
    )
    assert result.exit_code == 0, f"exit {result.exit_code}: {result.output}\n{result.exception}"
    assert "Latencia" in result.output or "Resultados" in result.output or "FPS" in result.output
    assert "Traceback" not in result.output


def test_all_commands_help():
    """Todos los comandos registrados deben responder --help con exit 0."""
    # Lista esperada según main.py (17 comandos)
    expected = [
        "check",
        "gsi-cfg",
        "gsi-listen",
        "capture-bench",
        "capture-snap",
        "input-emergency-test",
        "input-test",
        "match-cfg",
        "launch-options",
        "collect-frames",
        "label",
        "dataset-stats",
        "dataset-prepare",
        "detector-train",
        "detector-eval",
        "detector-predict",
        "detector-bench",
        "agent-calibrate",
        "run",
    ]
    for cmd in expected:
        result = runner.invoke(app, [cmd, "--help"])
        assert result.exit_code == 0, f"{cmd} --help failed: {result.output}"
        # cada help debe mencionar Usage o Options
        assert "Usage" in result.output or "Options" in result.output or "--help" in result.output

    # También verificar que app --help lista todos
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for cmd in expected:
        assert cmd in result.output, f"{cmd} no aparece en --help"
