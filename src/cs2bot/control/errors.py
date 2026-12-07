"""Excepciones del controlador de entrada."""

from __future__ import annotations


class InputError(Exception):
    """Error genérico de entrada (tecla inválida, plataforma no soportada, etc.)."""


class EmergencyStopError(InputError):
    """Se presionó la tecla de emergencia."""


class WindowNotFocusedError(InputError):
    """La ventana del juego no está en primer plano."""
