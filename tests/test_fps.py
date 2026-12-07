"""Tests de FPSMeter y FrameLimiter con clocks falsos."""

from __future__ import annotations

import pytest

from cs2bot.capture.fps import FPSMeter, FrameLimiter


def test_fps_zero_with_less_than_two_ticks() -> None:
    """Con 0 o 1 tick el FPS es 0.0."""
    meter = FPSMeter(window=10, clock=lambda: 0.0)
    assert meter.fps == 0.0
    meter.tick()
    assert meter.fps == 0.0


def test_fps_ten_ticks_at_0_1() -> None:
    """10 ticks a 0.1s => ~10 FPS."""
    times = [i * 0.1 for i in range(10)]
    it = iter(times)
    meter = FPSMeter(window=60, clock=lambda: next(it))
    for _ in range(10):
        meter.tick()
    assert meter.fps == pytest.approx(10.0, rel=0.05)


def test_fps_window_limits_intervals() -> None:
    """La ventana limita cuántos intervalos se promedian."""
    # 100 ticks a 0.01s, pero ventana 10 => solo últimos 10 intervalos
    times = [i * 0.01 for i in range(100)]
    it = iter(times)
    meter = FPSMeter(window=10, clock=lambda: next(it))
    for _ in range(100):
        meter.tick()
    # 10 intervalos de 0.01s => 100 FPS
    assert meter.fps == pytest.approx(100.0, rel=0.05)


def test_fps_zero_elapsed() -> None:
    """Si todos los tiempos son iguales, FPS es 0."""
    meter = FPSMeter(window=10, clock=lambda: 1.0)
    for _ in range(5):
        meter.tick()
    assert meter.fps == 0.0


def test_framelimiter_sleeps_remaining() -> None:
    """Debe dormir target_interval - tiempo_consumido."""
    # Intervalo para 10 FPS = 0.1s
    # clock: init=0.0, now=0.02 => remaining 0.08
    clocks = iter([0.0, 0.02, 0.10])
    sleeps: list[float] = []

    limiter = FrameLimiter(
        target_fps=10, clock=lambda: next(clocks), sleep=lambda s: sleeps.append(s)
    )
    limiter.wait()
    assert len(sleeps) == 1
    assert sleeps[0] == pytest.approx(0.08, rel=0.01)


def test_framelimiter_no_sleep_if_overdue() -> None:
    """Si ya se pasó el intervalo, no debe dormir."""
    clocks = iter([0.0, 0.15])
    sleeps: list[float] = []

    limiter = FrameLimiter(
        target_fps=10, clock=lambda: next(clocks), sleep=lambda s: sleeps.append(s)
    )
    limiter.wait()
    assert sleeps == []


def test_framelimiter_no_limit_when_zero() -> None:
    """Con target_fps <=0 no limita."""
    sleeps: list[float] = []
    limiter = FrameLimiter(target_fps=0, clock=lambda: 0.0, sleep=lambda s: sleeps.append(s))
    limiter.wait()
    limiter.wait()
    assert sleeps == []

    limiter2 = FrameLimiter(target_fps=-5, clock=lambda: 0.0, sleep=lambda s: sleeps.append(s))
    limiter2.wait()
    assert sleeps == []


def test_framelimiter_compensates_fixed_interval() -> None:
    """No debe dormir intervalo fijo, sino compensar."""
    # Simula dos frames con distinto tiempo consumido
    # Frame 1: consume 0.02, debe dormir 0.08 (para 10 FPS)
    # Frame 2: consume 0.05, debe dormir 0.05
    clocks = iter([0.0, 0.02, 0.10, 0.15, 0.20])
    sleeps: list[float] = []

    limiter = FrameLimiter(
        target_fps=10, clock=lambda: next(clocks), sleep=lambda s: sleeps.append(s)
    )
    limiter.wait()  # 0.02 => 0.08
    limiter.wait()  # 0.15 - 0.10 = 0.05 => 0.05
    assert sleeps[0] == pytest.approx(0.08, rel=0.01)
    assert sleeps[1] == pytest.approx(0.05, rel=0.01)
