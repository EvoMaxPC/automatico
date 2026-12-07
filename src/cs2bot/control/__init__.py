"""Control de teclado/mouse por SendInput (solo Windows, testeable en Linux)."""

from cs2bot.control.backend import FakeBackend, InputBackend, WindowsInputBackend
from cs2bot.control.controller import Controller, MAX_MOUSE_STEP, build_controller
from cs2bot.control.emergency import EmergencyStop
from cs2bot.control.errors import EmergencyStopError, InputError, WindowNotFocusedError
from cs2bot.control.keys import MOUSE_BUTTONS, SCANCODES, VK_CODES, resolve_scancode, resolve_vk

__all__ = [
    "Controller",
    "EmergencyStop",
    "EmergencyStopError",
    "FakeBackend",
    "InputBackend",
    "InputError",
    "MAX_MOUSE_STEP",
    "MOUSE_BUTTONS",
    "SCANCODES",
    "VK_CODES",
    "WindowNotFocusedError",
    "WindowsInputBackend",
    "build_controller",
    "resolve_scancode",
    "resolve_vk",
]
