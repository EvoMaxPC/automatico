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


def test_struct_sizes() -> None:
    """Tamaños de estructuras según arquitectura."""
    import ctypes

    from cs2bot.control.backend import INPUT, KEYBDINPUT, MOUSEINPUT

    is_64 = ctypes.sizeof(ctypes.c_void_p) == 8
    if is_64:
        assert ctypes.sizeof(INPUT) == 40, f"INPUT size {ctypes.sizeof(INPUT)} != 40 en 64 bits"
        assert ctypes.sizeof(MOUSEINPUT) == 32, f"MOUSEINPUT {ctypes.sizeof(MOUSEINPUT)} !=32"
        assert ctypes.sizeof(KEYBDINPUT) == 24, f"KEYBDINPUT {ctypes.sizeof(KEYBDINPUT)} !=24"
    else:
        assert ctypes.sizeof(INPUT) == 28, f"INPUT {ctypes.sizeof(INPUT)} !=28 en 32 bits"


def test_make_keyboard_input_fields() -> None:
    """Construir INPUT para tecla verifica campos."""
    import ctypes
    import sys

    from cs2bot.control.backend import INPUT, WindowsInputBackend

    # Usar backend con user32 falso para poder construir sin Windows real
    class FakeUser32:
        def SendInput(self, n, p, cbSize):
            return n

    backend = WindowsInputBackend(user32=FakeUser32()) if sys.platform != "win32" else WindowsInputBackend(user32=FakeUser32())
    inp = backend._make_keyboard_input(0x11, key_up=False)
    assert inp.type == 1  # INPUT_KEYBOARD
    assert inp.u.ki.wScan == 0x11
    assert inp.u.ki.dwFlags & 0x0008  # SCANCODE
    assert inp.u.ki.wVk == 0

    inp_up = backend._make_keyboard_input(0x11, key_up=True)
    assert inp_up.u.ki.dwFlags & 0x0002  # KEYUP


def test_make_mouse_input_fields() -> None:
    """Construir INPUT para mouse verifica campos."""
    import sys

    from cs2bot.control.backend import INPUT, WindowsInputBackend

    class FakeUser32:
        def SendInput(self, n, p, cbSize):
            return n

    backend = WindowsInputBackend(user32=FakeUser32())
    inp = backend._make_mouse_input(dx=10, dy=-5, flags=0x0001)
    assert inp.type == 0  # INPUT_MOUSE
    assert inp.u.mi.dx == 10
    assert inp.u.mi.dy == -5
    assert inp.u.mi.dwFlags == 0x0001


def test_windows_backend_fake_user32(monkeypatch) -> None:
    """WindowsInputBackend con user32 falso registra y verifica cbSize."""
    import ctypes

    from cs2bot.control.backend import INPUT, WindowsInputBackend

    class FakeUser32:
        def __init__(self):
            self.calls = []

        def SendInput(self, n, pInputs, cbSize):
            self.calls.append({"n": n, "cbSize": cbSize, "pInputs": pInputs})
            # Verificar que cbSize es sizeof(INPUT)
            assert cbSize == ctypes.sizeof(INPUT), f"cbSize {cbSize} != {ctypes.sizeof(INPUT)}"
            return n

    fake = FakeUser32()
    backend = WindowsInputBackend(user32=fake)
    # key_down/up
    backend.key_down(0x11)
    assert len(fake.calls) == 1
    assert fake.calls[-1]["cbSize"] == ctypes.sizeof(INPUT)
    assert fake.calls[-1]["n"] == 1
    backend.key_up(0x11)
    assert len(fake.calls) == 2
    # mouse_move
    backend.mouse_move_rel(5, 5)
    assert len(fake.calls) == 3
    # click (mouse down+up via mouse_button)
    backend.mouse_button("left", True)
    backend.mouse_button("left", False)
    assert len(fake.calls) == 5
    # Verificar que todos los calls usaron cbSize correcto
    for c in fake.calls:
        assert c["cbSize"] == ctypes.sizeof(INPUT)


def test_windows_backend_real_no_send() -> None:
    """En Windows real no enviamos nada, solo verificamos que se puede construir."""
    # Nunca enviamos entrada real en tests - ahora este test corre en Linux también con fake
    import ctypes
    import sys

    from cs2bot.control.backend import INPUT, WindowsInputBackend

    # Este test verifica que se puede construir con fake y el tamaño es correcto
    class FakeUser32:
        def SendInput(self, n, p, cbSize):
            return n

    backend = WindowsInputBackend(user32=FakeUser32())
    assert backend is not None
    # Verificar que el backend usa sizeof correcto
    assert ctypes.sizeof(INPUT) in (28, 40)


def test_windows_backend_real_skipif_no_send() -> None:
    """Hermético: verificar cbSize sin enviar (injected fake user32 para no depender de Windows)."""
    import ctypes

    from cs2bot.control.backend import INPUT, WindowsInputBackend

    class FakeUser32:
        def SendInput(self, n, p, cbSize):
            return n

    backend = WindowsInputBackend(user32=FakeUser32())
    assert backend is not None
    # Verificar tamaño
    is_64 = ctypes.sizeof(ctypes.c_void_p) == 8
    expected = 40 if is_64 else 28
    assert ctypes.sizeof(INPUT) == expected


def test_emergency_and_controller_default_windows() -> None:
    """Hermético: EmergencyStop y Controller con funciones por defecto (sin ventana real)."""
    from cs2bot.control.controller import Controller
    from cs2bot.control.emergency import EmergencyStop

    # EmergencyStop con función por defecto (no debe lanzar al construir)
    es = EmergencyStop("f10", is_pressed=lambda: False)
    assert es.key_name == "f10"
    # Controller con backend falso pero emergency real
    from cs2bot.control.backend import FakeBackend

    backend = FakeBackend()
    ctrl = Controller(backend=backend, emergency=es, window_title="test", require_focus=False)
    assert ctrl is not None


def test_no_wintypes_ulong_ptr_in_src() -> None:
    """Falla si aparece wintypes.ULONG_PTR en src/."""
    import pathlib

    src_root = pathlib.Path(__file__).parent.parent / "src"
    bad = "wintypes.ULONG_PTR"
    found = []
    for p in src_root.rglob("*.py"):
        text = p.read_text(encoding="utf-8")
        if bad in text:
            found.append(str(p.relative_to(src_root.parent)))
    assert not found, f"{bad} encontrado en {found}, usar ctypes.c_size_t"
