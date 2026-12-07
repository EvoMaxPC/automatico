"""Tests de iter_frames con capturas falsas."""

from __future__ import annotations

import time

import numpy as np
import pytest

from cs2bot.capture.stream import iter_frames


class FakeCapture:
    """Captura falsa que devuelve frames rápidos."""

    def __init__(self, width: int = 1280, height: int = 720) -> None:
        self.width = width
        self.height = height
        self.calls = 0

    def grab(self):  # type: ignore[no-untyped-def]
        self.calls += 1
        arr = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        arr[:, :] = self.calls % 255
        return arr


def test_iter_frames_stops_by_max_frames() -> None:
    """Se detiene exactamente tras max_frames."""
    cap = FakeCapture()
    frames = list(iter_frames(cap, target_fps=100, max_frames=3))
    assert len(frames) == 3
    assert cap.calls == 3
    for frame, ts in frames:
        assert frame.shape == (720, 1280, 3)
        assert isinstance(ts, float)


def test_iter_frames_stops_by_max_seconds() -> None:
    """Se detiene por max_seconds con tiempo real."""
    cap = FakeCapture()
    start = time.perf_counter()
    frames = list(iter_frames(cap, target_fps=100, max_seconds=0.15))
    elapsed = time.perf_counter() - start
    # Debe haber producido al menos 1 frame y no más de ~20 a 100 FPS
    assert 1 <= len(frames) <= 20
    assert elapsed >= 0.14
    assert elapsed < 0.6


def test_iter_frames_respects_fps_limit() -> None:
    """Con target_fps bajo debe tardar al menos (n-1)/fps."""
    cap = FakeCapture()
    target_fps = 10  # intervalo 0.1s
    max_frames = 3
    start = time.perf_counter()
    list(iter_frames(cap, target_fps=target_fps, max_frames=max_frames))
    elapsed = time.perf_counter() - start
    # 3 frames => 2 intervalos => ~0.2s
    assert elapsed >= 0.18
    # No debe tardar excesivamente más de 0.5s (tolerancia)
    assert elapsed < 0.5


def test_iter_frames_no_limit_when_zero() -> None:
    """Con target_fps=0 no debe limitar (muy rápido)."""
    cap = FakeCapture()
    start = time.perf_counter()
    frames = list(iter_frames(cap, target_fps=0, max_frames=5))
    elapsed = time.perf_counter() - start
    assert len(frames) == 5
    # Sin límite debe ser muy rápido (<0.1s)
    assert elapsed < 0.2


def test_iter_frames_timestamp_increasing() -> None:
    """Los timestamps deben ser crecientes."""
    cap = FakeCapture()
    frames = list(iter_frames(cap, target_fps=50, max_frames=5))
    timestamps = [ts for _, ts in frames]
    for a, b in zip(timestamps, timestamps[1:]):
        assert b >= a
