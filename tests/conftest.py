"""Fixture global para evitar que los tests abran ventanas reales y chequeos de foco."""

from __future__ import annotations

import pytest

# Lista de funciones de cv2 que no deben llamarse en tests
_CV2_GUI_FUNCS = ("imshow", "namedWindow", "waitKey", "waitKeyEx", "destroyWindow", "destroyAllWindows")


@pytest.fixture(autouse=True)
def _no_cv2_gui(monkeypatch):
    """Hace que cualquier intento de abrir GUI falle rápido.

    Los tests que necesiten simular GUI deben parchear explícitamente
    esas funciones después (monkeypatch.setattr).
    """
    try:
        import cv2  # type: ignore
    except Exception:
        # si cv2 no está disponible, no hacer nada
        yield
        return

    def _fail(*args, **kwargs):
        raise AssertionError("los tests no deben abrir ventanas")

    for name in _CV2_GUI_FUNCS:
        try:
            monkeypatch.setattr(cv2, name, _fail, raising=False)
        except Exception:
            pass
    yield


@pytest.fixture(autouse=True)
def _fake_foreground(monkeypatch, request):
    """Para todos los tests, simula que CS2 está al frente.

    Reemplaza las funciones reales de obtención de ventana (calibration.py y
    agent/runner.py y controller) por un fake que devuelve "Counter-Strike 2".
    Respeta los argumentos focus_check/get_foreground_title: si el test inyecta
    focus_check=False debe abortar; si no inyecta, asume True.

    Para desactivar en tests que prueben las funciones reales, usar:
        @pytest.mark.no_fake_foreground
    o @pytest.mark.real_foreground / @pytest.mark.allow_real_foreground
    """
    # permitir desactivación explícita
    if request.node.get_closest_marker("no_fake_foreground") or request.node.get_closest_marker("real_foreground") or request.node.get_closest_marker("allow_real_foreground"):
        yield
        return

    # parches para calibration.py
    try:
        import cs2bot.agent.calibration as calib_mod

        def fake_get_title():
            return "Counter-Strike 2"

        def fake_is_cs2_foreground(window_title=None, focus_check=None, get_foreground_title=None):
            title = ""
            if get_foreground_title is not None:
                try:
                    title = get_foreground_title() or ""
                except Exception:
                    title = ""
            else:
                title = "Counter-Strike 2"
            if focus_check is not None:
                try:
                    is_fg = bool(focus_check())
                except Exception:
                    is_fg = False
                return is_fg, title
            # sin inyección: en tests asumimos al frente
            return True, title

        monkeypatch.setattr(calib_mod, "_get_foreground_title", fake_get_title, raising=False)
        monkeypatch.setattr(calib_mod, "_is_cs2_foreground", fake_is_cs2_foreground, raising=False)
    except Exception:
        pass

    # parche para agent/runner.py
    try:
        import cs2bot.agent.runner as runner_mod

        def fake_runner_is_fg(window_title, focus_check=None):
            if focus_check is not None:
                try:
                    return bool(focus_check())
                except Exception:
                    return False
            return True

        monkeypatch.setattr(runner_mod, "is_cs2_foreground", fake_runner_is_fg, raising=False)
    except Exception:
        pass

    # parche para controller._default_focus_check
    try:
        import cs2bot.control.controller as ctrl_mod

        def fake_default_focus_check(window_title):
            return lambda: True

        monkeypatch.setattr(ctrl_mod, "_default_focus_check", fake_default_focus_check, raising=False)
    except Exception:
        pass

    yield
