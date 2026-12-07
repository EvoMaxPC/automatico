"""Chequeos de seguridad del entorno de experimentación.

Reglas que este módulo ayuda a hacer cumplir:
- El agente solo puede usar GSI, captura de pantalla e inputs simulados.
- Nunca se toca la memoria del proceso, no se inyectan DLLs ni se
  modifican archivos del juego.
- CS2 debe ejecutarse con ``-insecure`` (sin VAC) en un servidor local
  offline; nunca en matchmaking.
"""

from __future__ import annotations

import logging
from pathlib import Path

import psutil

from cs2bot.config import AppConfig, load_config

logger = logging.getLogger(__name__)


def assert_not_steamapps(path: Path | str) -> None:
    """Lanza ValueError si la ruta parece estar dentro de Steam.

    Es case-insensitive y mira la ruta resuelta, para evitar que el proyecto
    escriba accidentalmente dentro de la instalación del juego.
    """
    p = Path(path).expanduser()
    # No forzar que exista; resolve() sin strict
    try:
        resolved = str(p.resolve()).lower()
    except Exception:
        resolved = str(p).lower()
    if "steamapps" in resolved:
        raise ValueError(
            f"Ruta rechazada por seguridad: {path} contiene 'steamapps' y "
            "parece estar dentro de Steam o del juego. cs2bot nunca escribe en "
            "la carpeta del juego; generá el archivo en el proyecto y copialo "
            "manualmente."
        )


class SafetyError(Exception):
    """El entorno no cumple las reglas de seguridad del experimento."""


def _process_name(process: psutil.Process) -> str | None:
    """Devuelve el nombre ejecutable del proceso, o ``None`` si no se puede leer."""
    try:
        info = getattr(process, "info", None) or {}
        name = info.get("name")
        if name:
            return name
        return process.name()
    except (psutil.AccessDenied, psutil.NoSuchProcess, psutil.ZombieProcess):
        return None


def _matching_processes(process_name: str) -> list[psutil.Process]:
    """Lista los procesos cuyo nombre coincide con ``process_name`` (sin distinguir mayúsculas)."""
    target = process_name.lower()
    matches: list[psutil.Process] = []
    for process in psutil.process_iter(["name"]):
        name = _process_name(process)
        if name is not None and name.lower() == target:
            matches.append(process)
    return matches


def _cmdline(process: psutil.Process) -> list[str] | None:
    """Lee la línea de comandos de un proceso; ``None`` si no es accesible."""
    try:
        return process.cmdline()
    except psutil.AccessDenied:
        logger.warning("AccessDenied al leer la línea de comandos de %s", process)
        return None
    except (psutil.NoSuchProcess, psutil.ZombieProcess):
        return None


def is_cs2_running(config: AppConfig | None = None) -> bool:
    """Indica si hay algún proceso de CS2 en ejecución."""
    cfg = config or load_config()
    return bool(_matching_processes(cfg.game.process_name))


def cs2_has_insecure_flag(config: AppConfig | None = None) -> bool:
    """Indica si CS2 se lanzó con ``-insecure``.

    Devuelve ``False`` si CS2 no está corriendo o si no se pudo inspeccionar
    la línea de comandos (p. ej. ``AccessDenied``): en ese caso no se puede
    verificar el flag y se considera inseguro.
    """
    cfg = config or load_config()
    for process in _matching_processes(cfg.game.process_name):
        args = _cmdline(process)
        if args is None:
            continue
        if any(arg.lower() == "-insecure" for arg in args):
            return True
    return False


def assert_safe_environment(config: AppConfig | None = None) -> None:
    """Verifica que el entorno cumpla las reglas de seguridad.

    - Si CS2 no está corriendo, solo emite un warning (no es un error).
    - Si CS2 está corriendo con ``-insecure``, todo está bien.
    - Si CS2 está corriendo sin ``-insecure`` (o no se puede verificar),
      lanza ``SafetyError``.
    """
    cfg = config or load_config()

    if not is_cs2_running(cfg):
        logger.warning(
            "CS2 no está corriendo (%s). Los chequeos de seguridad quedan pendientes.",
            cfg.game.process_name,
        )
        return

    if not cs2_has_insecure_flag(cfg):
        raise SafetyError(
            "CS2 está corriendo SIN el flag -insecure. "
            "Cerrá el juego y volvé a lanzarlo con -insecure en un servidor "
            "local offline; el agente no debe ejecutarse con VAC activo."
        )

    logger.info("Entorno seguro: CS2 corriendo con -insecure.")
