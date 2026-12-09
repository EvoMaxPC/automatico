"""Tests foco para agent-calibrate: GetForegroundWindow, countdown, diff~0, --wait-focus."""

import time

import numpy as np
import pytest

import cs2bot.agent.calibration as calib

W, H = 1280, 720


def make_base():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, size=(H, W, 3), dtype=np.uint8)
    return img


def test_get_foreground_helpers_injected():
    # helper retorna tuple (bool, title) con inyección, sin depender de Windows real
    is_fg, title = calib._is_cs2_foreground("Counter-Strike 2", focus_check=lambda: True, get_foreground_title=lambda: "Counter-Strike 2 - Direct3D")
    assert is_fg is True
    assert "Counter-Strike" in title

    is_fg2, title2 = calib._is_cs2_foreground("Counter-Strike 2", focus_check=lambda: False, get_foreground_title=lambda: "Chrome")
    assert is_fg2 is False
    assert title2 == "Chrome"

    # custom title
    is_fg3, _ = calib._is_cs2_foreground("MyGame", focus_check=lambda: False, get_foreground_title=lambda: "MyGame v1")
    # focus_check overrides title check, so False still
    assert is_fg3 is False
    # sin focus_check, con fixture fake debe devolver True determinísticamente (no depender de ventana real)
    is_fg4, _ = calib._is_cs2_foreground("Counter-Strike 2", focus_check=lambda: True, get_foreground_title=lambda: "Counter-Strike 2")
    assert is_fg4 is True
    # también verificar que la fixture global finge ventana: sin inyección debe dar True por el fake de conftest
    is_fg5, t5 = calib._is_cs2_foreground("Counter-Strike 2")
    assert is_fg5 is True
    assert "Counter-Strike" in t5


def test_pre_move_focus_abort_no_movement(monkeypatch, tmp_path, capsys):
    """Antes de mover, si foco falso -> no enviar movimiento y abortar con título."""
    from cs2bot.agent.calibration import run_calibration

    class FakeEmergency:
        triggered = False

    class FakeCapture:
        def grab(self):
            return make_base()

    class FakeController:
        def __init__(self):
            self.moves = []
        def mouse_move(self, dx, dy):
            self.moves.append((dx, dy))
        def release_all(self):
            pass

    cap = FakeCapture()
    ctrl = FakeController()
    monkeypatch.setattr(time, "sleep", lambda s: None)

    with pytest.raises(RuntimeError, match="CS2 no está al frente"):
        run_calibration(
            capture=cap,
            controller=ctrl,
            emergency=FakeEmergency(),
            capture_w=W, capture_h=H,
            countdown_s=0, settle_s=0.01,
            output_path=tmp_path / "c.json",
            debug_dir=tmp_path / "dbg",
            focus_check=lambda: False,
            get_foreground_title=lambda: "Google Chrome",
            window_title="Counter-Strike 2",
        )
    # ningún movimiento enviado
    assert len(ctrl.moves) == 0
    out = capsys.readouterr().out
    assert "CS2 no está al frente (ventana actual: Google Chrome)" in out


def test_pre_move_focus_title_desconocida(monkeypatch, tmp_path, capsys):
    """Si título vacío, imprime 'desconocida'."""
    from cs2bot.agent.calibration import run_calibration

    class FakeEmergency:
        triggered = False
    class FakeCapture:
        def grab(self):
            return make_base()
    class FakeController:
        def mouse_move(self, dx, dy):
            pass
        def release_all(self):
            pass
    monkeypatch.setattr(time, "sleep", lambda s: None)
    with pytest.raises(RuntimeError, match="desconocida"):
        run_calibration(
            capture=FakeCapture(), controller=FakeController(),
            emergency=FakeEmergency(), capture_w=W, capture_h=H,
            countdown_s=0, settle_s=0.01,
            output_path=tmp_path / "o.json", debug_dir=tmp_path / "d",
            focus_check=lambda: False,
            get_foreground_title=lambda: "",
            window_title="Counter-Strike 2",
        )
    assert "desconocida" in capsys.readouterr().out.lower()


def test_countdown_prints_focus_status(monkeypatch, tmp_path, capsys):
    """Durante cuenta atrás, imprime cada segundo si CS2 está al frente o no."""
    from cs2bot.agent.calibration import run_calibration

    # caso al frente
    class FakeEmergency:
        triggered = False
    class FakeCapture:
        def __init__(self):
            self.n = 0
        def grab(self):
            # para no quedar en diff 0, devolver imágenes con shift simulado
            # pero necesitamos que calibración completa tenga éxito; Simplificamos usando captura que simula shift
            # Usaremos FakeCapture con offset como en otros tests
            return make_base()
    # Creamos captura que simula movimiento para que no falle por diff0
    base = make_base()
    class MovingCapture:
        def __init__(self, base):
            self.base = base
            self.off_x = 0
            self.off_y = 0
        def grab(self):
            return np.roll(np.roll(self.base, int(self.off_y), axis=0), int(self.off_x), axis=1)
    class MovingController:
        def __init__(self, cap):
            self.cap = cap
        def mouse_move(self, dx, dy):
            self.cap.off_x += -dx * 0.1
            self.cap.off_y += -dy * 0.1
        def release_all(self):
            pass

    cap = MovingCapture(base)
    ctrl = MovingController(cap)
    monkeypatch.setattr(time, "sleep", lambda s: None)

    # countdown 2s con foco True
    run_calibration(
        capture=cap, controller=ctrl, emergency=FakeEmergency(),
        capture_w=W, capture_h=H, countdown_s=2, settle_s=0.01,
        output_path=tmp_path / "c2.json", debug_dir=tmp_path / "dbg2",
        focus_check=lambda: True,
        get_foreground_title=lambda: "Counter-Strike 2",
        window_title="Counter-Strike 2",
    )
    out = capsys.readouterr().out
    # debe haber dos líneas de cuenta con "CS2 al frente"
    assert out.count("Calibración: enfoca CS2 en") == 2
    assert "CS2 al frente" in out
    # ahora con foco falso pero que no aborte en countdown (solo aborta antes de mover)
    cap2 = MovingCapture(base)
    ctrl2 = MovingController(cap2)
    # countdown imprime NO al frente pero aún intenta mover y ahí aborta (por pre-move)
    with pytest.raises(RuntimeError, match="CS2 no está al frente"):
        run_calibration(
            capture=cap2, controller=ctrl2, emergency=FakeEmergency(),
            capture_w=W, capture_h=H, countdown_s=1, settle_s=0.01,
            output_path=tmp_path / "c3.json", debug_dir=tmp_path / "dbg3",
            focus_check=lambda: False,
            get_foreground_title=lambda: "NotCS2",
            window_title="Counter-Strike 2",
        )
    out2 = capsys.readouterr().out
    assert "CS2 no está al frente (ventana actual: NotCS2)" in out2


def test_wait_focus_waits_and_counts(monkeypatch, tmp_path, capsys):
    """--wait-focus espera hasta 60s y luego cuenta 3s."""
    from cs2bot.agent.calibration import run_calibration

    base = make_base()
    class Cap:
        def __init__(self, b):
            self.b = b
            self.off_x = 0
            self.off_y = 0
        def grab(self):
            return np.roll(np.roll(self.b, int(self.off_y), axis=0), int(self.off_x), axis=1)
    class Ctrl:
        def __init__(self, cap):
            self.cap = cap
        def mouse_move(self, dx, dy):
            self.cap.off_x += -dx * 0.1
            self.cap.off_y += -dy * 0.1
        def release_all(self):
            pass

    # focus que tarda 2 checks en volverse True
    calls = {"n": 0}
    def focus_check():
        calls["n"] += 1
        return calls["n"] > 2
    def get_title():
        # no llamar focus_check de nuevo para no duplicar contador; usar estado
        return "Counter-Strike 2" if calls["n"] > 2 else "Chrome"

    cap = Cap(base)
    ctrl = Ctrl(cap)
    monkeypatch.setattr(time, "sleep", lambda s: None)

    run_calibration(
        capture=cap, controller=ctrl, emergency=type("E", (), {"triggered": False})(),
        capture_w=W, capture_h=H, countdown_s=5, settle_s=0.01,
        output_path=tmp_path / "wf.json", debug_dir=tmp_path / "wdbg",
        focus_check=focus_check,
        get_foreground_title=get_title,
        window_title="Counter-Strike 2",
        wait_focus=True,
    )
    out = capsys.readouterr().out
    assert "Esperando a que CS2 tenga el foco" in out
    # debe haber al menos 2 esperas y luego 3 cuentas
    assert out.count("Esperando...") >= 2
    assert out.count("Calibración: enfoca CS2 en") == 3
    assert "iniciando cuenta 3s" in out


def test_wait_focus_timeout(monkeypatch, tmp_path):
    from cs2bot.agent.calibration import run_calibration

    monkeypatch.setattr(time, "sleep", lambda s: None)
    with pytest.raises(RuntimeError, match="tras 60s"):
        run_calibration(
            capture=type("C", (), {"grab": lambda self: make_base()})(),
            controller=type("Ctrl", (), {"mouse_move": lambda self, dx, dy: None, "release_all": lambda self: None})(),
            emergency=type("E", (), {"triggered": False})(),
            capture_w=W, capture_h=H,
            countdown_s=0, settle_s=0.01,
            output_path=tmp_path / "t.json", debug_dir=tmp_path / "td",
            focus_check=lambda: False,
            get_foreground_title=lambda: "Desktop",
            window_title="Counter-Strike 2",
            wait_focus=True,
        )


def test_diff_zero_distinguishes_focus_incorrect(monkeypatch, tmp_path):
    """Diff ~0 con foco incorrecto -> mensaje foco, con foco correcto -> mouse no movió."""
    from cs2bot.agent.calibration import run_calibration

    class FakeEmergency:
        triggered = False

    # Captura que siempre devuelve misma imagen => diff 0
    def make_capture():
        img = make_base()
        return type("C", (), {"grab": lambda self: img})()

    ctrl = type("Ctrl", (), {"mouse_move": lambda self, dx, dy: None, "release_all": lambda self: None})()

    monkeypatch.setattr(time, "sleep", lambda s: None)

    # foco incorrecto
    with pytest.raises(RuntimeError) as ei:
        run_calibration(
            capture=make_capture(), controller=ctrl, emergency=FakeEmergency(),
            capture_w=W, capture_h=H, countdown_s=0, settle_s=0.01,
            output_path=tmp_path / "a.json", debug_dir=tmp_path / "da",
            focus_check=lambda: False,
            get_foreground_title=lambda: "Visual Studio Code",
            window_title="Counter-Strike 2",
        )
        msg = str(ei.value)
        assert "CS2 no está al frente (ventana actual: Visual Studio Code)" in msg
        # puede ser abortado antes de mover (solo foco) o en diff~0 con ambos mensajes
        # aceptamos ambos, pero verificamos que contiene indicación de foco
        assert "CS2 no está al frente" in msg

    # foco correcto => mouse no movió
    with pytest.raises(RuntimeError) as ei2:
        run_calibration(
            capture=make_capture(), controller=ctrl, emergency=FakeEmergency(),
            capture_w=W, capture_h=H, countdown_s=0, settle_s=0.01,
            output_path=tmp_path / "b.json", debug_dir=tmp_path / "db",
            focus_check=lambda: True,
            get_foreground_title=lambda: "Counter-Strike 2",
            window_title="Counter-Strike 2",
        )
    msg2 = str(ei2.value)
    assert "el mouse no movió la vista" in msg2
    assert "CS2 no está al frente" not in msg2


def test_window_title_configurable(monkeypatch, tmp_path, capsys):
    """Título configurable default 'Counter-Strike 2'."""
    from cs2bot.agent.calibration import run_calibration
    # título custom MyCS2, foco debe coincidir
    base = make_base()
    # usar custom title y focus_check que simula título MyCS2
    is_fg, title = calib._is_cs2_foreground("MyCustomCS2", focus_check=lambda: True, get_foreground_title=lambda: "MyCustomCS2 - Running")
    assert is_fg

    # run con título custom y foco falso con título que contiene custom
    base = make_base()
    class Cap:
        def __init__(self, b):
            self.b = b
            self.off_x = 0
            self.off_y = 0
        def grab(self):
            return np.roll(np.roll(self.b, int(self.off_y), axis=0), int(self.off_x), axis=1)
    class Ctrl:
        def __init__(self, cap):
            self.cap = cap
        def mouse_move(self, dx, dy):
            self.cap.off_x += -dx * 0.1
            self.cap.off_y += -dy * 0.1
        def release_all(self):
            pass
    cap = Cap(base)
    ctrl = Ctrl(cap)
    monkeypatch.setattr(time, "sleep", lambda s: None)
    # debe pasar con título custom
    run_calibration(
        capture=cap, controller=ctrl, emergency=type("E", (), {"triggered": False})(),
        capture_w=W, capture_h=H, countdown_s=0, settle_s=0.01,
        output_path=tmp_path / "cust.json", debug_dir=tmp_path / "cdbg",
        focus_check=lambda: True,
        get_foreground_title=lambda: "MyCustomCS2",
        window_title="MyCustomCS2",
    )
    assert (tmp_path / "cust.json").exists()


def test_cli_help_includes_wait_focus():
    from typer.testing import CliRunner
    from cs2bot.main import app
    runner = CliRunner()
    result = runner.invoke(app, ["agent-calibrate", "--help"])
    assert result.exit_code == 0
    assert "--wait-focus" in result.output
    assert "60" in result.output or "foco" in result.output.lower()


def test_no_platform_dependency():
    """Ningún test depende de plataforma real: siempre inyectamos focus_check."""
    # Este test solo verifica que el default en Linux no bloquea
    is_fg, _ = calib._is_cs2_foreground("Counter-Strike 2", focus_check=None, get_foreground_title=None)
    # En Linux debe ser True
    import sys
    if sys.platform != "win32":
        assert is_fg is True
    # Con inyección siempre determinístico
    assert calib._is_cs2_foreground("X", focus_check=lambda: False)[0] is False
    assert calib._is_cs2_foreground("X", focus_check=lambda: True)[0] is True
