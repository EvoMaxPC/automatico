"""Tests de Controller con FakeBackend y emergencia."""

from __future__ import annotations

import time

import pytest

from cs2bot.control.backend import FakeBackend
from cs2bot.control.controller import MAX_MOUSE_STEP, Controller, build_controller
from cs2bot.control.emergency import EmergencyStop
from cs2bot.control.errors import EmergencyStopError, WindowNotFocusedError
from cs2bot.config import load_config


def make_controller(
    require_focus=False,
    focus_check=None,
    is_pressed=lambda: False,
    wall_title="Counter-Strike 2",
):
    """Helper para crear controller de test."""
    backend = FakeBackend()
    emergency = EmergencyStop("f10", is_pressed=is_pressed, poll_interval=0.005)
    ctrl = Controller(
        backend=backend,
        emergency=emergency,
        window_title=wall_title,
        require_focus=require_focus,
        focus_check=focus_check,
        sleep=lambda s: None,  # no esperar realmente
    )
    return ctrl, backend, emergency


def test_tap_generates_down_then_up() -> None:
    """tap genera key_down y key_up en orden."""
    ctrl, backend, _ = make_controller()
    ctrl.tap("a", duration=0.01)
    assert backend.events[0] == ("key_down", 0x1E)  # a
    assert backend.events[1] == ("key_up", 0x1E)
    # No debe quedar presionado
    assert not ctrl._pressed_keys


def test_hold_generates_down_then_up() -> None:
    ctrl, backend, _ = make_controller()
    ctrl.hold("w", 0.01)
    assert ("key_down", 0x11) in backend.events  # w = 0x11
    assert ("key_up", 0x11) in backend.events


def test_click_generates_down_up() -> None:
    ctrl, backend, _ = make_controller()
    ctrl.click("left", duration=0.01)
    assert ("mouse_down", "left") in backend.events
    assert ("mouse_up", "left") in backend.events


def test_release_all_suelta_todo() -> None:
    ctrl, backend, _ = make_controller()
    ctrl.key_down("w")
    ctrl.key_down("a")
    ctrl.mouse_down("left")
    assert len(ctrl._pressed_keys) == 2
    assert len(ctrl._pressed_buttons) == 1
    backend.events.clear()
    ctrl.release_all()
    # Debe haber key_up por cada una y mouse_up
    assert len([e for e in backend.events if e[0] == "key_up"]) == 2
    assert ("mouse_up", "left") in backend.events
    assert not ctrl._pressed_keys
    assert not ctrl._pressed_buttons
    # Idempotente
    ctrl.release_all()
    assert not ctrl._pressed_keys


def test_context_manager_suelta_al_salir() -> None:
    backend = FakeBackend()
    emergency = EmergencyStop("f10", is_pressed=lambda: False)
    with Controller(backend, emergency, require_focus=False) as ctrl:
        ctrl.key_down("w")
        assert len(ctrl._pressed_keys) == 1
    # Al salir debe soltar
    assert len(ctrl._pressed_keys) == 0
    assert ("key_up", 0x11) in backend.events


def test_emergency_triggers_next_action_raises() -> None:
    """Al dispararse, siguiente acción lanza y no envía."""
    ctrl, backend, emergency = make_controller(is_pressed=lambda: False)
    # Simular emergencia disparada
    emergency._event.set()
    assert emergency.triggered
    with pytest.raises(EmergencyStopError):
        ctrl.key_down("a")
    # No debe haber enviado nada nuevo
    assert backend.events == []


def test_emergency_callback_releases_keys() -> None:
    """Callback de emergencia suelta teclas incluso si bloqueado."""
    backend = FakeBackend()
    emergency = EmergencyStop("f10", is_pressed=lambda: False, poll_interval=0.005)
    ctrl = Controller(backend, emergency, require_focus=False, sleep=lambda s: None)
    ctrl.key_down("w")
    assert len(ctrl._pressed_keys) == 1
    # Simular trigger vía callback (como lo haría el hilo)
    # El controller ya registró release_all como callback
    emergency._event.set()
    # Ejecutar callbacks manualmente (simula hilo)
    for cb in list(emergency._callbacks):
        cb()
    # Debe haber soltado
    assert not ctrl._pressed_keys
    assert ("key_up", 0x11) in backend.events


def test_pause_interruptible() -> None:
    """Pause larga se interrumpe rápido cuando emergencia se dispara."""
    # emergency que se dispara tras 0.05s
    def make_is_pressed():
        start = time.perf_counter()
        def check():
            return (time.perf_counter() - start) > 0.05
        return check

    backend = FakeBackend()
    emergency = EmergencyStop("f10", is_pressed=make_is_pressed(), poll_interval=0.005)
    ctrl = Controller(backend, emergency, require_focus=False)
    emergency.start()
    try:
        start = time.perf_counter()
        with pytest.raises(EmergencyStopError):
            ctrl.pause(5.0)  # debería interrumpirse en ~0.05s
        elapsed = time.perf_counter() - start
        assert elapsed < 1.0
        assert elapsed >= 0.03
    finally:
        emergency.stop()


def test_focus_wrong_raises_no_events() -> None:
    """Ventana equivocada lanza WindowNotFocusedError sin eventos."""
    def focus_false():
        return False

    ctrl, backend, _ = make_controller(require_focus=True, focus_check=focus_false, wall_title="CS2")
    with pytest.raises(WindowNotFocusedError):
        ctrl.key_down("w")
    assert backend.events == []


def test_focus_correct_works() -> None:
    def focus_true():
        return True

    ctrl, backend, _ = make_controller(require_focus=True, focus_check=focus_true, wall_title="CS2")
    ctrl.key_down("w")
    assert ("key_down", 0x11) in backend.events


def test_require_focus_false_no_check() -> None:
    def focus_false():
        return False

    ctrl, backend, _ = make_controller(require_focus=False, focus_check=focus_false, wall_title="CS2")
    ctrl.key_down("w")
    assert ("key_down", 0x11) in backend.events


def test_mouse_move_clamp_and_round() -> None:
    ctrl, backend, _ = make_controller()
    # 500 > 200 debe clampar a 200
    ctrl.mouse_move(500, -500)
    assert ("mouse_move", "200,-200") in backend.events
    backend.events.clear()
    # 60.6 -> 61 redondeo
    ctrl.mouse_move(60.6, 60.4)
    assert ("mouse_move", "61,60") in backend.events
    # 0,0 no envía
    backend.events.clear()
    ctrl.mouse_move(0.1, 0.1)  # round 0,0
    assert backend.events == []


def test_build_controller_dry_run(monkeypatch: pytest.MonkeyPatch) -> None:
    """build_controller dry_run usa FakeBackend y no chequea ventana."""
    cfg = load_config()
    # Parchear safety para que no busque CS2
    monkeypatch.setattr("cs2bot.control.controller.assert_safe_environment", lambda c: None)
    ctrl = build_controller(cfg, dry_run=True, require_focus=True)
    assert isinstance(ctrl._backend, FakeBackend)
    assert not ctrl._require_focus
    # Debe poder hacer acciones sin foco
    ctrl.key_down("a")
    assert ctrl._backend.events  # type: ignore[attr-defined]


def test_controller_emergency_triggered_before_action() -> None:
    """Si emergencia ya disparada, no envía evento nuevo."""
    backend = FakeBackend()
    emergency = EmergencyStop("f10", is_pressed=lambda: False)
    emergency._event.set()
    ctrl = Controller(backend, emergency, require_focus=False)
    backend.events.clear()
    with pytest.raises(EmergencyStopError):
        ctrl.mouse_move(10, 10)
    assert backend.events == []
