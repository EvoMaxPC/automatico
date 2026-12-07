"""Tests de backends."""

from __future__ import annotations

import sys

import pytest

from cs2bot.control.backend import FakeBackend, WindowsInputBackend
from cs2bot.control.errors import InputError


def test_fake_backend_records_events() -> None:
    """FakeBackend registra tuplas."""
    fb = FakeBackend()
    fb.key_down(0x11)
    fb.key_up(0x11)
    fb.mouse_move_rel(10, 20)
    fb.mouse_button("left", True)
    fb.mouse_button("left", False)

    assert ("key_down", 0x11) in fb.events
    assert ("key_up", 0x11) in fb.events
    assert ("mouse_move", "10,20") in fb.events
    assert ("mouse_down", "left") in fb.events
    assert ("mouse_up", "left") in fb.events


def test_fake_backend_no_send() -> None:
    """FakeBackend no lanza."""
    fb = FakeBackend()
    # No debe lanzar aunque lo llamemos muchas veces
    for _ in range(10):
        fb.key_down(0x1E)
        fb.key_up(0x1E)


def test_windows_backend_non_windows_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """En no-Windows el constructor lanza InputError."""
    monkeypatch.setattr(sys, "platform", "linux")
    with pytest.raises(InputError) as exc:
        WindowsInputBackend()
    assert "Windows" in str(exc.value)


def test_windows_backend_non_windows_message(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "darwin")
    with pytest.raises(InputError, match="solo está soportado en Windows"):
        WindowsInputBackend()


@pytest.mark.skipif(sys.platform != "win32", reason="Solo Windows real")
def test_windows_backend_real_no_send() -> None:
    """En Windows real no enviamos nada, solo verificamos que se puede construir."""
    # Nunca enviamos entrada real en tests
    backend = WindowsInputBackend()
    assert backend is not None
