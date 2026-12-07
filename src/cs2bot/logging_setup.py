"""Configuración de logging: consola + logs/app.log."""

from __future__ import annotations

import logging
from pathlib import Path

from cs2bot.config import PROJECT_ROOT

LOG_DIR = PROJECT_ROOT / "logs"
LOG_FILE = LOG_DIR / "app.log"

_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


def setup_logging(level: int = logging.INFO) -> None:
    """Configura el logger raíz para escribir en consola y en logs/app.log.

    Es idempotente: solo configura el logger raíz la primera vez que se llama.
    """
    root = logging.getLogger()
    if root.handlers:
        return

    root.setLevel(level)

    formatter = logging.Formatter(_FORMAT, datefmt="%Y-%m-%d %H:%M:%S")

    console = logging.StreamHandler()
    console.setFormatter(formatter)
    root.addHandler(console)

    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
    except OSError as exc:
        # Si no se puede escribir el archivo, se sigue solo con consola.
        logging.getLogger(__name__).warning(
            "No se pudo abrir el archivo de log %s: %s", LOG_FILE, exc
        )
        return

    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)
