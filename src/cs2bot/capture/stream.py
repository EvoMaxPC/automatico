"""Generador de frames con limitación de FPS."""

from __future__ import annotations

import time
from collections.abc import Iterator

import numpy as np
from numpy.typing import NDArray

from cs2bot.capture.fps import FrameLimiter
from cs2bot.capture.screen import ScreenCapture


def iter_frames(
    capture: ScreenCapture,
    target_fps: float,
    max_frames: int | None = None,
    max_seconds: float | None = None,
) -> Iterator[tuple[NDArray[np.uint8], float]]:
    """Produce (frame, timestamp) respetando el límite de FPS.

    Args:
        capture: Captura configurada.
        target_fps: FPS objetivo (<=0 sin límite).
        max_frames: Si se indica, se detiene tras esa cantidad.
        max_seconds: Si se indica, se detiene tras ese tiempo.

    Yields:
        Tupla (frame BGR, timestamp en segundos).
    """
    limiter = (
        FrameLimiter(target_fps) if target_fps is not None and target_fps > 0 else None
    )
    start = time.perf_counter()
    count = 0

    while True:
        if max_frames is not None and count >= max_frames:
            break
        if max_seconds is not None and (time.perf_counter() - start) >= max_seconds:
            break

        frame = capture.grab()
        timestamp = time.time()
        yield frame, timestamp
        count += 1

        if limiter is not None:
            limiter.wait()
