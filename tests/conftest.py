"""Fixture global para evitar que los tests abran ventanas reales, chequeos de foco y hermeticidad."""
from __future__ import annotations
import pathlib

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

@pytest.fixture(autouse=True)
def _hermetic_env(monkeypatch, request):
    """Hermeticidad: evita que tests dependan de máquina real (console.log, Steam, navmesh). Se desactiva con @pytest.mark.real_env."""
    if request.node.get_closest_marker("real_env"):
        yield
        return
    # (i) autodetección getpos -> FileNotFoundError
    try:
        import cs2bot.vision.getpos as gp_mod
        def _fake_resolve(*_a, **_kw):
            raise FileNotFoundError("hermetic: no console.log autodetect en tests")
        monkeypatch.setattr(gp_mod, "resolve_getpos_log_path", _fake_resolve, raising=False)
    except Exception:
        pass
    # (ii) resolve_game_cfg_dir -> no encontrado (respeta install_path y llamadas explícitas con inyección)
    try:
        import cs2bot.match.cfg as mcfg
        orig_resolve = mcfg.resolve_game_cfg_dir
        def _fake_game_cfg(cfg=None, registry_reader=None, fallback_candidates=None, **_kw):
            try:
                if cfg is not None and getattr(getattr(cfg, "game", None), "install_path", None):
                    return orig_resolve(cfg, registry_reader=registry_reader, fallback_candidates=fallback_candidates)
            except Exception:
                pass
            # si el test inyecta explícitamente registry/fallback, respetar
            if registry_reader is not None or fallback_candidates is not None:
                return orig_resolve(cfg, registry_reader=registry_reader, fallback_candidates=fallback_candidates)
            raise FileNotFoundError("hermetic: no SteamPath en tests")
        monkeypatch.setattr(mcfg, "resolve_game_cfg_dir", _fake_game_cfg, raising=False)
    except Exception:
        pass
    # (iii) evitar cargar .nav real en tests no-nav (de_dust2.nav)
    try:
        import cs2bot.nav.navmesh as nvm
        orig_load = nvm.load_navmesh
        def _fake_load(path, *a, **kw):
            pp = pathlib.Path(path)
            if "de_dust2.nav" in str(pp):
                raise FileNotFoundError(f"hermetic: no navmesh {pp} en tests sin real_env")
            return orig_load(path, *a, **kw)
        monkeypatch.setattr(nvm, "load_navmesh", _fake_load, raising=False)
    except Exception:
        pass
    yield
