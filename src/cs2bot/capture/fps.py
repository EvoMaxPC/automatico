"""Medición y limitación de FPS."""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable


class FPSMeter:
    """Mide FPS como promedio móvil sobre los últimos intervalos."""

    def __init__(
        self, window: int = 60, clock: Callable[[], float] = time.perf_counter
    ) -> None:
        """Inicializa el medidor.

        Args:
            window: Cantidad máxima de intervalos a promediar.
            clock: Función que devuelve el tiempo actual (inyectable para tests).
        """
        self._window = max(1, window)
        self._clock = clock
        self._times: deque[float] = deque(maxlen=self._window + 1)

    def tick(self) -> None:
        """Registra un nuevo frame."""
        self._times.append(self._clock())

    @property
    def fps(self) -> float:
        """FPS promedio sobre la ventana (0.0 si hay <2 ticks)."""
        if len(self._times) < 2:
            return 0.0
        elapsed = self._times[-1] - self._times[0]
        if elapsed <= 0:
            return 0.0
        intervals = len(self._times) - 1
        return intervals / elapsed


class FrameLimiter:
    """Limita la tasa de frames durmiendo lo justo."""

    def __init__(
        self,
        target_fps: float,
        clock: Callable[[], float] = time.perf_counter,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Inicializa el limitador.

        Args:
            target_fps: FPS objetivo (<=0 desactiva el límite).
            clock: Reloj inyectable.
            sleep: Función de espera inyectable.
        """
        self._target_fps = target_fps
        self._clock = clock
        self._sleep = sleep
        self._interval = 1.0 / target_fps if target_fps > 0 else 0.0
        self._last = self._clock()

    def wait(self) -> None:
        """Duerme lo necesario para no superar el FPS objetivo."""
        if self._target_fps <= 0 or self._interval <= 0:
            self._last = self._clock()
            return
        now = self._clock()
        elapsed = now - self._last
        remaining = self._interval - elapsed
        if remaining > 0:
            self._sleep(remaining)
            self._last = self._clock()
        else:
            self._last = now
