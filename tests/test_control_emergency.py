"""Tests de EmergencyStop."""

from __future__ import annotations

import time

import pytest

from cs2bot.control.emergency import EmergencyStop
from cs2bot.control.errors import InputError


def test_emergency_invalid_key_raises() -> None:
    """Tecla inválida lanza InputError al construir."""
    with pytest.raises(InputError) as exc:
        EmergencyStop("teclainvalida")
    assert "teclainvalida" in str(exc.value)


def test_emergency_triggered_via_fake_is_pressed() -> None:
    """Con is_pressed falso->True se dispara en <1s."""
    calls = {"count": 0}

    def is_pressed():
        calls["count"] += 1
        # Primeros 2 polls falso, luego True
        return calls["count"] > 2

    em = EmergencyStop("f10", is_pressed=is_pressed, poll_interval=0.01)
    assert not em.triggered
    em.start()
    try:
        # Debe dispararse rápido
        assert em.wait(timeout=1.0) is True
        assert em.triggered
    finally:
        em.stop()


def test_emergency_callbacks_called() -> None:
    """Callbacks se ejecutan al dispararse."""
    hit = []

    def is_pressed():
        return True

    em = EmergencyStop("f10", is_pressed=is_pressed, poll_interval=0.005)
    em.add_callback(lambda: hit.append(1))
    em.add_callback(lambda: hit.append(2))
    em.start()
    try:
        em.wait(timeout=1.0)
        # Dar tiempo a que callbacks se ejecuten
        time.sleep(0.05)
        assert 1 in hit
        assert 2 in hit
    finally:
        em.stop()


def test_emergency_callback_exception_not_kill() -> None:
    """Callback que lanza no mata el hilo y otros callbacks sí corren."""
    hit = []

    def is_pressed():
        return True

    def bad_cb():
        raise RuntimeError("fail")

    em = EmergencyStop("f10", is_pressed=is_pressed, poll_interval=0.005)
    em.add_callback(bad_cb)
    em.add_callback(lambda: hit.append("ok"))
    em.start()
    try:
        assert em.wait(timeout=1.0) is True
        time.sleep(0.05)
        assert "ok" in hit
    finally:
        em.stop()


def test_emergency_stop_idempotent() -> None:
    """stop() idempotente."""
    em = EmergencyStop("f10", is_pressed=lambda: False, poll_interval=0.01)
    em.start()
    em.stop()
    em.stop()  # no debe lanzar
    assert not em.triggered


def test_emergency_context_manager() -> None:
    """Context manager start/stop."""
    em = EmergencyStop("f10", is_pressed=lambda: False, poll_interval=0.01)
    with em:
        assert em._thread is not None and em._thread.is_alive()
    # Al salir debe estar detenido
    assert em._thread is None or not em._thread.is_alive()


def test_emergency_not_triggered_initially() -> None:
    em = EmergencyStop("f10", is_pressed=lambda: False)
    assert not em.triggered
    assert em.key_name == "f10"


def test_emergency_triggered_property() -> None:
    """Triggered es Event."""
    em = EmergencyStop("f10", is_pressed=lambda: False)
    em._event.set()
    assert em.triggered
    em._event.clear()
    assert not em.triggered
