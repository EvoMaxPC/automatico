"""Tests de los chequeos de seguridad con psutil mockeado."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import psutil
import pytest

from cs2bot.config import AppConfig, load_config
from cs2bot.safety import (
    SafetyError,
    assert_safe_environment,
    cs2_has_insecure_flag,
    is_cs2_running,
)


class FakeProcess:
    """Proceso falso con la mínima interfaz de psutil.Process que usa safety.py."""

    def __init__(self, name: str, cmdline: list[str] | None = None) -> None:
        self.info: dict[str, Any] = {"name": name}
        self._cmdline = cmdline

    def cmdline(self) -> list[str]:
        if self._cmdline is None:
            raise AssertionError("Este proceso falso no define cmdline")
        return self._cmdline


@pytest.fixture()
def config() -> AppConfig:
    """Configuración real del repositorio (config/config.yaml)."""
    return load_config()


def patch_processes(monkeypatch: pytest.MonkeyPatch, processes: list[FakeProcess]) -> None:
    """Reemplaza psutil.process_iter para devolver los procesos indicados."""

    def fake_process_iter(attrs: Any = None) -> Iterator[FakeProcess]:
        return iter(processes)

    monkeypatch.setattr(psutil, "process_iter", fake_process_iter)


def test_cs2_not_running(monkeypatch: pytest.MonkeyPatch, config: AppConfig) -> None:
    """Sin CS2 en ejecución no hay error: solo un warning."""
    patch_processes(monkeypatch, [FakeProcess("explorer.exe"), FakeProcess("chrome.exe")])

    assert is_cs2_running(config) is False
    assert cs2_has_insecure_flag(config) is False
    assert_safe_environment(config)  # no debe lanzar


def test_cs2_running_with_insecure(monkeypatch: pytest.MonkeyPatch, config: AppConfig) -> None:
    """CS2 con -insecure es un entorno seguro."""
    patch_processes(
        monkeypatch,
        [FakeProcess("cs2.exe", ["cs2.exe", "-insecure", "-novid"])],
    )

    assert is_cs2_running(config) is True
    assert cs2_has_insecure_flag(config) is True
    assert_safe_environment(config)  # no debe lanzar


def test_cs2_running_without_insecure(monkeypatch: pytest.MonkeyPatch, config: AppConfig) -> None:
    """CS2 sin -insecure debe abortar con SafetyError."""
    patch_processes(
        monkeypatch,
        [FakeProcess("CS2.exe", ["CS2.exe", "-novid"])],
    )

    assert is_cs2_running(config) is True
    assert cs2_has_insecure_flag(config) is False
    with pytest.raises(SafetyError, match="-insecure"):
        assert_safe_environment(config)


@pytest.mark.parametrize(
    "exception",
    [psutil.AccessDenied(pid=1234), psutil.NoSuchProcess(pid=1234)],
    ids=["access_denied", "no_such_process"],
)
def test_cmdline_not_accessible(
    monkeypatch: pytest.MonkeyPatch, config: AppConfig, exception: Exception
) -> None:
    """Si no se puede leer la línea de comandos no se crashea y se falla cerrado."""
    class UnreadableProcess(FakeProcess):
        def cmdline(self) -> list[str]:
            raise exception

    patch_processes(monkeypatch, [UnreadableProcess("cs2.exe")])

    assert is_cs2_running(config) is True
    assert cs2_has_insecure_flag(config) is False
    with pytest.raises(SafetyError):
        assert_safe_environment(config)
