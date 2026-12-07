"""Recolección de frames con deduplicación y GSI opcional."""

from __future__ import annotations

import cv2  # type: ignore[import-untyped]
import numpy as np


def frame_difference(a: np.ndarray, b: np.ndarray) -> float:
    """Diferencia absoluta media entre versiones reducidas a gris 64x36, normalizada 0..1."""
    if a is None or b is None:
        return 1.0
    if a.ndim == 3:
        ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    else:
        ga = a  # type: ignore[assignment]
    if b.ndim == 3:
        gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    else:
        gb = b  # type: ignore[assignment]
    ga_small = cv2.resize(ga, (64, 36), interpolation=cv2.INTER_AREA)
    gb_small = cv2.resize(gb, (64, 36), interpolation=cv2.INTER_AREA)
    diff = cv2.absdiff(ga_small, gb_small)
    return float(np.mean(diff) / 255.0)
