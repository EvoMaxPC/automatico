"""Nombres de clases para detección."""

from __future__ import annotations

CLASS_NAMES: tuple[str, ...] = ("ct", "t")
"""Clase 0 = CT, clase 1 = T. Se etiquetan todos los visibles."""

CLASS_TO_ID: dict[str, int] = {name: i for i, name in enumerate(CLASS_NAMES)}
ID_TO_CLASS: dict[int, str] = {i: name for i, name in enumerate(CLASS_NAMES)}
