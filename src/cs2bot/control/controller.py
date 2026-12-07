"""Controlador de entrada con foco, límite de mouse y emergencia."""

from __future__ import annotations

import atexit
import logging
import sys
import time
from collections.abc import Callable
from types import TracebackType

from cs2bot.config import AppConfig
from cs2bot.control.backend import FakeBackend, InputBackend, WindowsInputBackend
from cs2bot.control.emergency import EmergencyStop
from cs2bot.control.errors import EmergencyStopError, InputError, WindowNotFocusedError
from cs2bot.control.keys import MOUSE_BUTTONS, resolve_scancode
from cs2bot.safety import assert_safe_environment

logger = logging.getLogger(__name__)

MAX_MOUSE_STEP = 200


def _default_focus_check(window_title: str) -> Callable[[], bool]:
    """Crea la función que verifica si la ventana con título está enfocada."""

    def _check() -> bool:
        if sys.platform != "win32":
            raise InputError("El chequeo de foco solo está soportado en Windows")
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return False
        length = user32.GetWindowTextLengthW(hwnd)
        if length == 0:
            return False
        buff = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buff, length + 1)
        title = buff.value or ""
        return window_title.lower() in title.lower()

    return _check


class Controller:
    """Envía entrada de forma segura."""

    def __init__(
        self,
        backend: InputBackend,
        emergency: EmergencyStop,
        window_title: str | None = None,
        require_focus: bool = True,
        sleep: Callable[[float], None] | None = None,
        focus_check: Callable[[], bool] | None = None,
    ) -> None:
        """Inicializa el controlador.

        Args:
            backend: Backend de entrada.
            emergency: Detector de emergencia.
            window_title: Título de ventana que debe estar enfocada.
            require_focus: Si True, verifica foco antes de cada acción.
            sleep: Función sleep inyectable.
            focus_check: Función de foco inyectable (sin args, bool).
        """
        self._backend = backend
        self._emergency = emergency
        self._window_title = window_title
        self._require_focus = require_focus
        self._sleep = sleep
        self._focus_check = focus_check
        if focus_check is None and window_title is not None and require_focus:
            self._focus_check = _default_focus_check(window_title)

        self._pressed_keys: set[int] = set()
        self._pressed_buttons: set[str] = set()
        self._pressed_names: dict[int, str] = {}

        # Registrar callback para soltar todo al dispararse la emergencia
        try:
            self._emergency.add_callback(self.release_all)
        except Exception:
            pass

        # atexit para soltar todo al salir
        try:
            atexit.register(self.release_all)
        except Exception:
            pass

    def _check_emergency(self) -> None:
        """Lanza si la emergencia está disparada."""
        if self._emergency.triggered:
            # release_all ya fue llamado por callback, pero lo aseguramos
            try:
                self.release_all()
            except Exception:
                pass
            raise EmergencyStopError(f"Emergencia activada ({self._emergency.key_name})")

    def _check_focus(self) -> None:
        """Lanza si la ventana no está enfocada."""
        if not self._require_focus:
            return
        if self._window_title is None:
            return
        checker = self._focus_check
        if checker is None:
            return
        try:
            focused = checker()
        except InputError:
            raise
        except Exception as exc:
            raise InputError(f"Error al verificar foco de ventana: {exc}") from exc
        if not focused:
            raise WindowNotFocusedError(
                f"La ventana '{self._window_title}' no está en primer plano"
            )

    def _before_action(self) -> None:
        """Chequeos previos a cada acción."""
        self._check_emergency()
        self._check_focus()

    def _wait_interruptible(self, seconds: float) -> None:
        """Espera interrumpible por emergencia."""
        if seconds <= 0:
            return
        # Usar emergency.wait para ser interrumpible
        if self._emergency is not None:
            self._emergency.wait(timeout=seconds)
            # Al despertar, verificar si fue por emergencia
            if self._emergency.triggered:
                try:
                    self.release_all()
                except Exception:
                    pass
                raise EmergencyStopError(f"Emergencia activada durante espera ({self._emergency.key_name})")
        elif self._sleep is not None:
            self._sleep(seconds)
        else:
            time.sleep(seconds)

    # -- API pública --

    def key_down(self, name: str) -> None:
        """Presiona una tecla."""
        self._before_action()
        sc = resolve_scancode(name)
        self._backend.key_down(sc)
        self._pressed_keys.add(sc)
        self._pressed_names[sc] = name

    def key_up(self, name: str) -> None:
        """Suelta una tecla."""
        self._before_action()
        sc = resolve_scancode(name)
        # Siempre intentar soltar, incluso si no estaba trackeada
        try:
            self._backend.key_up(sc)
        finally:
            self._pressed_keys.discard(sc)
            self._pressed_names.pop(sc, None)

    def tap(self, name: str, duration: float = 0.05) -> None:
        """Presiona y suelta una tecla tras duration."""
        self.key_down(name)
        try:
            self._wait_interruptible(duration)
        finally:
            # Debe soltar incluso si hubo emergencia durante la espera
            sc = resolve_scancode(name)
            try:
                self._backend.key_up(sc)
            except Exception:
                pass
            self._pressed_keys.discard(sc)
            self._pressed_names.pop(sc, None)
            # Si emergencia se disparó durante el wait, propagar
            if self._emergency.triggered:
                raise EmergencyStopError(f"Emergencia activada ({self._emergency.key_name})")

    def hold(self, name: str, duration: float) -> None:
        """Mantiene presionada una tecla durante duration."""
        self.key_down(name)
        try:
            self._wait_interruptible(duration)
        finally:
            sc = resolve_scancode(name)
            try:
                self._backend.key_up(sc)
            except Exception:
                pass
            self._pressed_keys.discard(sc)
            self._pressed_names.pop(sc, None)
            if self._emergency.triggered:
                raise EmergencyStopError(f"Emergencia activada ({self._emergency.key_name})")

    def mouse_move(self, dx: float, dy: float) -> None:
        """Mueve el mouse relativo, con clamp y redondeo."""
        self._before_action()
        ix = int(round(dx))
        iy = int(round(dy))
        # clamp por llamada
        ix = max(-MAX_MOUSE_STEP, min(MAX_MOUSE_STEP, ix))
        iy = max(-MAX_MOUSE_STEP, min(MAX_MOUSE_STEP, iy))
        if ix == 0 and iy == 0:
            return
        self._backend.mouse_move_rel(ix, iy)

    def mouse_down(self, button: str = "left") -> None:
        """Presiona botón de mouse."""
        self._before_action()
        if button not in MOUSE_BUTTONS:
            raise InputError(f"Botón desconocido '{button}'. Válidos: {', '.join(MOUSE_BUTTONS)}")
        self._backend.mouse_button(button, True)
        self._pressed_buttons.add(button)

    def mouse_up(self, button: str = "left") -> None:
        """Suelta botón de mouse."""
        self._before_action()
        if button not in MOUSE_BUTTONS:
            raise InputError(f"Botón desconocido '{button}'. Válidos: {', '.join(MOUSE_BUTTONS)}")
        try:
            self._backend.mouse_button(button, False)
        finally:
            self._pressed_buttons.discard(button)

    def click(self, button: str = "left", duration: float = 0.05) -> None:
        """Click de mouse."""
        self.mouse_down(button)
        try:
            self._wait_interruptible(duration)
        finally:
            try:
                self._backend.mouse_button(button, False)
            except Exception:
                pass
            self._pressed_buttons.discard(button)
            if self._emergency.triggered:
                raise EmergencyStopError(f"Emergencia activada ({self._emergency.key_name})")

    def release_all(self) -> None:
        """Suelta todas las teclas y botones (nunca lanza)."""
        # Copiar para iterar seguro
        keys = list(self._pressed_keys)
        buttons = list(self._pressed_buttons)
        for sc in keys:
            try:
                self._backend.key_up(sc)
            except Exception:
                pass
        for btn in buttons:
            try:
                self._backend.mouse_button(btn, False)
            except Exception:
                pass
        self._pressed_keys.clear()
        self._pressed_names.clear()
        self._pressed_buttons.clear()

    def pause(self, seconds: float) -> None:
        """Espera interrumpible por emergencia."""
        self._before_action()
        self._wait_interruptible(seconds)

    def __enter__(self) -> Controller:
        try:
            self._emergency.start()
        except Exception:
            pass
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        try:
            self.release_all()
        except Exception:
            pass
        try:
            self._emergency.stop()
        except Exception:
            pass


def build_controller(
    config: AppConfig,
    dry_run: bool = False,
    require_focus: bool = True,
) -> Controller:
    """Fábrica que crea un Controller desde la config.

    Llama a assert_safe_environment y usa emergency_key y window_title.
    """
    assert_safe_environment(config)

    emergency_key = config.input.emergency_key
    window_title = config.game.window_title

    if dry_run:
        # En dry_run no usar el polling real de Windows (fallaría en Linux)
        emergency = EmergencyStop(emergency_key, is_pressed=lambda: False)
        backend: InputBackend = FakeBackend()
        # En dry_run desactivar chequeo de foco
        controller = Controller(
            backend=backend,
            emergency=emergency,
            window_title=window_title if require_focus else None,
            require_focus=False,
            focus_check=lambda: True,
        )
        return controller

    emergency = EmergencyStop(emergency_key)
    # Real: intentar backend de Windows
    backend = WindowsInputBackend()
    controller = Controller(
        backend=backend,
        emergency=emergency,
        window_title=window_title,
        require_focus=require_focus,
    )
    return controller
