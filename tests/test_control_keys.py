"""Tests de resolución de teclas."""

from __future__ import annotations

import pytest

from cs2bot.control.errors import InputError
from cs2bot.control.keys import MOUSE_BUTTONS, SCANCODES, VK_CODES, resolve_scancode, resolve_vk


def test_resolve_scancode_valid() -> None:
    """Resuelve scancodes válidos."""
    assert resolve_scancode("a") == SCANCODES["a"]
    assert resolve_scancode("W") == SCANCODES["w"]  # case-insensitive
    assert resolve_scancode("F10") == SCANCODES["f10"]
    assert resolve_scancode("space") == SCANCODES["space"]
    assert resolve_scancode("up") == SCANCODES["up"]


def test_resolve_scancode_case_insensitive() -> None:
    """Normaliza a minúsculas."""
    assert resolve_scancode("A") == resolve_scancode("a")
    assert resolve_scancode("Space") == resolve_scancode("space")
    assert resolve_scancode("F1") == resolve_scancode("f1")


def test_resolve_scancode_invalid_lists_valid() -> None:
    """Inválido lanza InputError con lista."""
    with pytest.raises(InputError) as exc:
        resolve_scancode("noexiste")
    msg = str(exc.value)
    assert "noexiste" in msg
    assert "a" in msg.lower() or "Válidas" in msg


def test_resolve_vk_valid() -> None:
    """Resuelve VK válidos."""
    assert resolve_vk("a") == VK_CODES["a"]
    assert resolve_vk("F10") == VK_CODES["f10"]
    assert resolve_vk("esc") == VK_CODES["esc"]


def test_resolve_vk_case_insensitive() -> None:
    assert resolve_vk("ESC") == resolve_vk("esc")
    assert resolve_vk("F1") == resolve_vk("f1")


def test_resolve_vk_invalid_lists_valid() -> None:
    with pytest.raises(InputError) as exc:
        resolve_vk("teclainvalida")
    msg = str(exc.value)
    assert "teclainvalida" in msg
    assert "Válidas" in msg


def test_mouse_buttons_tuple() -> None:
    assert "left" in MOUSE_BUTTONS
    assert "right" in MOUSE_BUTTONS
    assert "middle" in MOUSE_BUTTONS
