"""Backends de entrada: Windows real y Fake para tests."""

from __future__ import annotations

import ctypes
import sys
from typing import Protocol

from cs2bot.control.errors import InputError

# Constantes Win32 (sin importar nada de Windows a nivel de módulo)
INPUT_MOUSE = 0
INPUT_KEYBOARD = 1

KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_SCANCODE = 0x0008

MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_MIDDLEDOWN = 0x0020
MOUSEEVENTF_MIDDLEUP = 0x0040

# Scancodes que requieren EXTENDEDKEY (flechas)
EXTENDED_SCANCODES = {0x48, 0x50, 0x4B, 0x4D}

# Tipos Windows correctos sin depender de wintypes (ULONG_PTR no existe en wintypes)
ULONG_PTR = ctypes.c_size_t
DWORD = ctypes.c_uint32
WORD = ctypes.c_uint16
LONG = ctypes.c_int32

# Estructuras Windows definidas a nivel de módulo para poder construirlas en Linux
class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", LONG),
        ("dy", LONG),
        ("mouseData", DWORD),
        ("dwFlags", DWORD),
        ("time", DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", WORD),
        ("wScan", WORD),
        ("dwFlags", DWORD),
        ("time", DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", DWORD),
        ("wParamL", WORD),
        ("wParamH", WORD),
    ]


class INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("mi", MOUSEINPUT),
        ("ki", KEYBDINPUT),
        ("hi", HARDWAREINPUT),
    ]


class INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [
        ("type", DWORD),
        ("u", INPUT_UNION),
    ]


def _get_user32():
    """Obtiene user32 con argtypes declarados (lazy, solo Windows)."""
    # Usar instancia propia, no ctypes.windll compartido
    user32 = ctypes.WinDLL("user32", use_last_error=True)  # type: ignore[attr-defined]
    # SendInput
    try:
        user32.SendInput.argtypes = (ctypes.c_uint, ctypes.POINTER(INPUT), ctypes.c_int)
        user32.SendInput.restype = ctypes.c_uint
    except Exception:
        pass
    return user32


class InputBackend(Protocol):
    """Protocolo mínimo para enviar entrada."""

    def key_down(self, scancode: int) -> None:
        """Presionar tecla por scancode."""

    def key_up(self, scancode: int) -> None:
        """Soltar tecla por scancode."""

    def mouse_move_rel(self, dx: int, dy: int) -> None:
        """Mover mouse relativo."""

    def mouse_button(self, button: str, down: bool) -> None:
        """Presionar/soltar botón de mouse."""


class FakeBackend:
    """Backend falso que solo registra eventos."""

    def __init__(self) -> None:
        """Inicializa la lista de eventos vacía."""
        self.events: list[tuple[str, int | str]] = []

    def key_down(self, scancode: int) -> None:
        self.events.append(("key_down", scancode))

    def key_up(self, scancode: int) -> None:
        self.events.append(("key_up", scancode))

    def mouse_move_rel(self, dx: int, dy: int) -> None:
        self.events.append(("mouse_move", f"{dx},{dy}"))

    def mouse_button(self, button: str, down: bool) -> None:
        action = "mouse_down" if down else "mouse_up"
        self.events.append((action, button))

    def press_vk(self, vk: int) -> None:
        self.events.append(("press_vk", vk))


class WindowsInputBackend:
    """Backend real con SendInput (solo Windows)."""

    def __init__(self, user32=None) -> None:
        """Valida plataforma y prepara ctypes de forma perezosa.

        Args:
            user32: instancia inyectada para tests (dependency injection).
        """
        if sys.platform != "win32" and user32 is None:
            raise InputError("El control de entrada real solo está soportado en Windows")
        self._user32 = user32
        # Verificamos tamaños esperados según arquitectura
        # No necesitamos cargar user32 aquí si se inyecta

    def _get_user32(self):
        if self._user32 is not None:
            return self._user32
        return _get_user32()

    def _send_input(self, inputs):  # type: ignore[no-untyped-def]
        """Envía uno o más INPUT y verifica el retorno."""
        user32 = self._get_user32()
        n = len(inputs)
        sent = user32.SendInput(n, inputs, ctypes.sizeof(INPUT))
        if sent != n:
            err = ctypes.get_last_error()
            raise InputError(f"SendInput falló (ret={sent}, err={err})")

    def _make_keyboard_input(self, scancode: int, key_up: bool = False):  # type: ignore[no-untyped-def]
        """Crea un INPUT de teclado."""
        flags = KEYEVENTF_SCANCODE
        if scancode in EXTENDED_SCANCODES:
            flags |= KEYEVENTF_EXTENDEDKEY
        if key_up:
            flags |= KEYEVENTF_KEYUP
        ki = KEYBDINPUT(wVk=0, wScan=scancode, dwFlags=flags, time=0, dwExtraInfo=0)
        inp = INPUT(type=INPUT_KEYBOARD, u=INPUT_UNION(ki=ki))
        return inp

    def _make_mouse_input(self, dx: int = 0, dy: int = 0, flags: int = 0):  # type: ignore[no-untyped-def]
        """Crea un INPUT de mouse."""
        mi = MOUSEINPUT(dx=dx, dy=dy, mouseData=0, dwFlags=flags, time=0, dwExtraInfo=0)
        inp = INPUT(type=INPUT_MOUSE, u=INPUT_UNION(mi=mi))
        return inp

    def key_down(self, scancode: int) -> None:
        inp = self._make_keyboard_input(scancode, key_up=False)
        arr = (INPUT * 1)(inp)
        self._send_input(arr)

    def key_up(self, scancode: int) -> None:
        inp = self._make_keyboard_input(scancode, key_up=True)
        arr = (INPUT * 1)(inp)
        self._send_input(arr)

    def mouse_move_rel(self, dx: int, dy: int) -> None:
        inp = self._make_mouse_input(dx=dx, dy=dy, flags=MOUSEEVENTF_MOVE)
        arr = (INPUT * 1)(inp)
        self._send_input(arr)

    def mouse_button(self, button: str, down: bool) -> None:
        if button == "left":
            flag = MOUSEEVENTF_LEFTDOWN if down else MOUSEEVENTF_LEFTUP
        elif button == "right":
            flag = MOUSEEVENTF_RIGHTDOWN if down else MOUSEEVENTF_RIGHTUP
        elif button == "middle":
            flag = MOUSEEVENTF_MIDDLEDOWN if down else MOUSEEVENTF_MIDDLEUP
        else:
            raise InputError(f"Botón desconocido '{button}'")
        inp = self._make_mouse_input(flags=flag)
        arr = (INPUT * 1)(inp)
        self._send_input(arr)
