"""Backends de entrada: Windows real y Fake para tests."""

from __future__ import annotations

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


class WindowsInputBackend:
    """Backend real con SendInput (solo Windows)."""

    def __init__(self) -> None:
        """Valida plataforma y prepara ctypes de forma perezosa."""
        if sys.platform != "win32":
            raise InputError("El control de entrada real solo está soportado en Windows")
        # Verificamos que las structs tengan el tamaño esperado en 64 bits.
        # Los imports de ctypes.windll se hacen solo acá para no romper Linux.
        try:
            import ctypes  # noqa: F401

            # Pre-chequeo ligero: intentar cargar user32
            ctypes.windll.user32  # type: ignore[attr-defined]
        except Exception as exc:
            raise InputError(f"No se pudo inicializar el backend de Windows: {exc}") from exc

    def _send_input(self, inputs):  # type: ignore[no-untyped-def]
        """Envía uno o más INPUT y verifica el retorno."""
        import ctypes

        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]

        n = len(inputs)
        # INPUT es un array de la struct; ctypes lo maneja
        sent = user32.SendInput(n, inputs, ctypes.sizeof(inputs[0]))
        if sent != n:
            err = kernel32.GetLastError()
            raise InputError(f"SendInput falló (ret={sent}, err={err})")

    def _make_keyboard_input(self, scancode: int, key_up: bool = False):  # type: ignore[no-untyped-def]
        """Crea un INPUT de teclado."""
        import ctypes
        from ctypes import wintypes

        # Definiciones locales para no contaminar el módulo en Linux
        class MOUSEINPUT(ctypes.Structure):
            _fields_ = [
                ("dx", ctypes.c_long),
                ("dy", ctypes.c_long),
                ("mouseData", wintypes.DWORD),
                ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD),
                ("dwExtraInfo", wintypes.ULONG_PTR),
            ]

        class KEYBDINPUT(ctypes.Structure):
            _fields_ = [
                ("wVk", wintypes.WORD),
                ("wScan", wintypes.WORD),
                ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD),
                ("dwExtraInfo", wintypes.ULONG_PTR),
            ]

        class HARDWAREINPUT(ctypes.Structure):
            _fields_ = [
                ("uMsg", wintypes.DWORD),
                ("wParamL", wintypes.WORD),
                ("wParamH", wintypes.WORD),
            ]

        class INPUT_UNION(ctypes.Union):
            _fields_ = [
                ("ki", KEYBDINPUT),
                ("mi", MOUSEINPUT),
                ("hi", HARDWAREINPUT),
            ]

        class INPUT(ctypes.Structure):
            _anonymous_ = ("union",)
            _fields_ = [
                ("type", wintypes.DWORD),
                ("union", INPUT_UNION),
            ]

        flags = KEYEVENTF_SCANCODE
        if scancode in EXTENDED_SCANCODES:
            flags |= KEYEVENTF_EXTENDEDKEY
        if key_up:
            flags |= KEYEVENTF_KEYUP

        ki = KEYBDINPUT(wVk=0, wScan=scancode, dwFlags=flags, time=0, dwExtraInfo=0)
        inp = INPUT(type=INPUT_KEYBOARD, union=INPUT_UNION(ki=ki))
        return inp

    def _make_mouse_input(self, dx: int = 0, dy: int = 0, flags: int = 0):  # type: ignore[no-untyped-def]
        """Crea un INPUT de mouse."""
        import ctypes
        from ctypes import wintypes

        class MOUSEINPUT(ctypes.Structure):
            _fields_ = [
                ("dx", ctypes.c_long),
                ("dy", ctypes.c_long),
                ("mouseData", wintypes.DWORD),
                ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD),
                ("dwExtraInfo", wintypes.ULONG_PTR),
            ]

        class KEYBDINPUT(ctypes.Structure):
            _fields_ = [
                ("wVk", wintypes.WORD),
                ("wScan", wintypes.WORD),
                ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD),
                ("dwExtraInfo", wintypes.ULONG_PTR),
            ]

        class HARDWAREINPUT(ctypes.Structure):
            _fields_ = [
                ("uMsg", wintypes.DWORD),
                ("wParamL", wintypes.WORD),
                ("wParamH", wintypes.WORD),
            ]

        class INPUT_UNION(ctypes.Union):
            _fields_ = [
                ("ki", KEYBDINPUT),
                ("mi", MOUSEINPUT),
                ("hi", HARDWAREINPUT),
            ]

        class INPUT(ctypes.Structure):
            _anonymous_ = ("union",)
            _fields_ = [
                ("type", wintypes.DWORD),
                ("union", INPUT_UNION),
            ]

        mi = MOUSEINPUT(dx=dx, dy=dy, mouseData=0, dwFlags=flags, time=0, dwExtraInfo=0)
        inp = INPUT(type=INPUT_MOUSE, union=INPUT_UNION(mi=mi))
        return inp

    def key_down(self, scancode: int) -> None:
        inp = self._make_keyboard_input(scancode, key_up=False)
        arr = (type(inp) * 1)(inp)
        self._send_input(arr)

    def key_up(self, scancode: int) -> None:
        inp = self._make_keyboard_input(scancode, key_up=True)
        arr = (type(inp) * 1)(inp)
        self._send_input(arr)

    def mouse_move_rel(self, dx: int, dy: int) -> None:
        inp = self._make_mouse_input(dx=dx, dy=dy, flags=MOUSEEVENTF_MOVE)
        arr = (type(inp) * 1)(inp)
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
        arr = (type(inp) * 1)(inp)
        self._send_input(arr)
