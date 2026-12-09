"""Hilo de captura que conserva solo el último frame (Bloque C)."""

from __future__ import annotations

import threading
import time
from typing import Any

from cs2bot.capture.fps import FPSMeter


class CaptureThread:
    """Captura en hilo que guarda solo el último frame con timestamp."""

    def __init__(self, capture, clock=time.monotonic):
        self.capture = capture
        self.clock = clock
        self._lock = threading.Lock()
        self._latest: tuple[Any, float] | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._frame_id = 0
        self._fps_meter = FPSMeter(window=60, clock=clock)

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, name="cs2bot-capture", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=2.0)
            self._thread = None

    def _loop(self):
        while not self._stop_event.is_set():
            try:
                frame = self.capture.grab()
                t = self.clock()
                with self._lock:
                    self._latest = (frame, t)
                    self._frame_id += 1
                try:
                    self._fps_meter.tick()
                except Exception:
                    pass
            except Exception:
                # en caso de error de captura, dormir un poco
                time.sleep(0.05)
                continue
            # no limiter, dejar que el hilo vaya a máxima velocidad; el cuello es inferencia
            # pequeña pausa para no saturar CPU
            time.sleep(0.005)

    @property
    def fps(self) -> float:
        try:
            return self._fps_meter.fps
        except Exception:
            return 0.0

    def get_latest(self) -> tuple[Any, float, int] | None:
        """Retorna (frame, timestamp, frame_id) o None si no hay."""
        with self._lock:
            if self._latest is None:
                return None
            frame, t = self._latest
            return frame, t, self._frame_id

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *args):
        self.stop()
