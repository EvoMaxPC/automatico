"""Tecla de emergencia global por polling."""

from __future__ import annotations

import ctypes
import logging
import sys
import threading
import time
from collections.abc import Callable
from types import TracebackType

from cs2bot.control.errors import InputError
from cs2bot.control.keys import resolve_vk

logger = logging.getLogger(__name__)


def _get_user32_emergency():
    user32 = ctypes.WinDLL("user32", use_last_error=True)  # type: ignore[attr-defined]
    try:
        user32.GetAsyncKeyState.argtypes = (ctypes.c_int,)
        user32.GetAsyncKeyState.restype = ctypes.c_short
    except Exception:
        pass
    return user32


def _default_is_pressed(vk_code: int) -> Callable[[], bool]:
    """Crea la función de polling por defecto con GetAsyncKeyState."""

    def _check() -> bool:
        if sys.platform != "win32":
            raise InputError("La tecla de emergencia real solo está soportada en Windows")
        user32 = _get_user32_emergency()
        state = user32.GetAsyncKeyState(vk_code)
        return bool(state & 0x8000)

    return _check


class EmergencyStop:
    """Hilo que detecta la tecla de emergencia."""

    def __init__(
        self,
        key_name: str,
        is_pressed: Callable[[], bool] | None = None,
        poll_interval: float = 0.01,
    ) -> None:
        """Inicializa el detector.

        Args:
            key_name: Nombre de la tecla (resuelto con VK).
            is_pressed: Función que indica si la tecla está presionada (inyectable).
            poll_interval: Segundos entre polls.
        """
        self._vk = resolve_vk(key_name)
        self._key_name = key_name.strip().lower()
        self._is_pressed = is_pressed if is_pressed is not None else _default_is_pressed(self._vk)
        self._poll_interval = max(0.001, poll_interval)
        self._event = threading.Event()
        self._callbacks: list[Callable[[], None]] = []
        self._thread: threading.Thread | None = None
        self._stop_requested = False
        self._lock = threading.Lock()

    @property
    def triggered(self) -> bool:
        """Indica si la emergencia fue disparada."""
        return self._event.is_set()

    @property
    def key_name(self) -> str:
        """Nombre de la tecla configurada."""
        return self._key_name

    def add_callback(self, fn: Callable[[], None]) -> None:
        """Registra un callback a ejecutar al dispararse."""
        with self._lock:
            self._callbacks.append(fn)

    def start(self) -> None:
        """Arranca el hilo de polling (idempotente)."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_requested = False
            self._thread = threading.Thread(
                target=self._poll_loop, name="cs2bot-emergency", daemon=True
            )
            self._thread.start()

    def stop(self) -> None:
        """Detiene el hilo (idempotente)."""
        with self._lock:
            thread = self._thread
        if thread is None:
            return
        self._stop_requested = True
        if thread.is_alive():
            thread.join(timeout=1.0)
        with self._lock:
            self._thread = None
            self._stop_requested = False

    def wait(self, timeout: float | None = None) -> bool:
        """Espera hasta que se dispare o expire el timeout."""
        return self._event.wait(timeout=timeout)

    def _poll_loop(self) -> None:
        """Loop que hace polling y dispara_callbacks."""
        try:
            while not self._stop_requested and not self._event.is_set():
                try:
                    pressed = self._is_pressed()
                except InputError:
                    logger.error("EmergencyStop no soportado en esta plataforma")
                    break
                except Exception as exc:
                    logger.exception("Error en is_pressed de emergencia: %s", exc)
                    pressed = False

                if pressed:
                    self._event.set()
                    with self._lock:
                        cbs = list(self._callbacks)
                    for cb in cbs:
                        try:
                            cb()
                        except Exception:
                            logger.exception("Callback de emergencia falló")
                    break

                time.sleep(self._poll_interval)
        finally:
            pass

    def __enter__(self) -> EmergencyStop:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.stop()

    def __del__(self) -> None:
        try:
            self.stop()
        except Exception:
            pass
