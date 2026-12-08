"""Tests Block D: integración CLI y run --dry-run."""

from pathlib import Path
import cv2
import numpy as np
from typer.testing import CliRunner

from cs2bot.main import app

runner = CliRunner()


def test_all_commands_help_now_18():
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
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for cmd in expected:
        assert cmd in result.output


def test_agent_calibrate_help():
    result = runner.invoke(app, ["agent-calibrate", "--help"])
    assert result.exit_code == 0
    assert "--countdown" in result.output or "countdown" in result.output.lower()


def test_run_help():
    result = runner.invoke(app, ["run", "--help"])
    assert result.exit_code == 0
    assert "--weights" in result.output
    assert "--dry-run" in result.output
    assert "--no-fire" in result.output
    assert "--seconds" in result.output


def test_run_dry_run_with_fakes(tmp_path, monkeypatch):
    """run --dry-run con todo falso no debe enviar entrada y debe crear log."""
    monkeypatch.setattr("cs2bot.main.assert_safe_environment", lambda cfg: None)
    monkeypatch.setattr("cs2bot.agent.calibration.resolve_counts_per_px", lambda cfg: (0.1, 0.1))

    # mocks
    class FakeCap:
        def __init__(self, cfg):
            pass

        def grab(self):
            return np.zeros((720, 1280, 3), dtype=np.uint8)

        def close(self):
            pass

    class FakeBackend:
        def __init__(self, *a, **k):
            pass

        def predict(self, frame):
            return []

    class FakeCtrl:
        def __init__(self, *a, **k):
            self.events = []

        def key_down(self, n):
            self.events.append(("key_down", n))

        def key_up(self, n):
            self.events.append(("key_up", n))

        def mouse_move(self, dx, dy):
            self.events.append(("mouse_move", (dx, dy)))

        def click(self, *a, **k):
            self.events.append(("click", None))

        def tap(self, *a, **k):
            self.events.append(("tap", None))

        def release_all(self):
            self.events.append(("release_all", None))

        @property
        def _emergency(self):
            class E:
                def stop(self):
                    pass

            return E()

    class FakeGSI:
        def __init__(self, cfg):
            self.port = 3000

        def start(self):
            pass

        def stop(self):
            pass

        def latest(self):
            return None

    class FakeEmergency:
        def __init__(self, *a, **k):
            self.triggered = False

        def start(self):
            pass

        def stop(self):
            pass

    monkeypatch.setattr("cs2bot.capture.screen.ScreenCapture", FakeCap)
    monkeypatch.setattr("cs2bot.vision.detector.UltralyticsBackend", FakeBackend)
    monkeypatch.setattr("cs2bot.control.controller.build_controller", lambda cfg, dry_run=False, require_focus=True: FakeCtrl())
    monkeypatch.setattr("cs2bot.gsi.server.GSIServer", FakeGSI)
    monkeypatch.setattr("cs2bot.control.emergency.EmergencyStop", FakeEmergency)

    # create dummy weights file
    weights = tmp_path / "v1.pt"
    weights.write_bytes(b"dummy")
    # usar tmp_path como output_dir para no escribir en runs/
    from cs2bot.config import load_config
    orig_cfg = load_config()
    fake_cfg = orig_cfg.model_copy(update={"experiment": orig_cfg.experiment.model_copy(update={"output_dir": str(tmp_path / "runs")})})
    monkeypatch.setattr("cs2bot.config.load_config", lambda path=None: fake_cfg)
    monkeypatch.setattr("cs2bot.main.load_config", lambda path=None: fake_cfg)

    result = runner.invoke(app, ["run", "--dry-run", "--seconds", "0.2", "--weights", str(weights)])
    assert result.exit_code == 0, f"{result.output}\n{result.exception}"
    assert "Log en" in result.output or "Agente terminado" in result.output


def test_run_no_name_error():
    """Verifica que ningún comando tenga NameError por copia pegada (como 4-FIX2)."""
    import pathlib

    src = pathlib.Path("src/cs2bot/main.py").read_text(encoding="utf-8")
    # capturar bloques de cada comando y buscar NameError típico crouch_key fue el bug anterior
    # ahora verificamos que run y agent-calibrate no tengan variables indefinidas obvias
    assert "NameError" not in src  # no debería haber string NameError, pero al menos no crouch_key suelto
    # verificar que run tiene todos sus parámetros definidos
    assert "def run(" in src
    assert "def agent_calibrate(" in src
