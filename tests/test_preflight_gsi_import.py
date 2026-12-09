"""Tests preflight GSI fix — import, port en uso, fakes, walk_packages."""
import sys
import pkgutil
import importlib
from pathlib import Path

import pytest

from cs2bot.config import load_config
from cs2bot.gsi.models import parse_gamestate

def make_fake_gamestate():
    payload = {
        "auth": {"token": "cs2bot-local-token"},
        "player": {"state": {"health": 100}, "match_stats": {"kills": 2, "deaths": 1}, "team": "CT"},
        "map": {"name": "de_dust2", "phase": "live"},
        "round": {"phase": "live"},
        "allplayers": {}
    }
    return parse_gamestate(payload)


def test_preflight_gsi_fake_with_data(tmp_path):
    from cs2bot.preflight import run_preflight
    cfg = load_config()
    fake_gs = make_fake_gamestate()
    class FakeServer:
        def latest(self):
            return fake_gs
    res = run_preflight(cfg, gsi_server=FakeServer(), is_cs2_running_fn=lambda: True, cs2_has_insecure_fn=lambda: True, is_admin_fn=lambda: False, is_cs2_elevated_fn=lambda: False, focus_check=lambda: True, disk_usage_fn=lambda p: 10*1024**3, version_fn=lambda: {"python":"3.11","torch":None,"ultralytics":None,"openvino":None}, capture_grab_fn=lambda: __import__("numpy").zeros((720,1280,3), dtype=__import__("numpy").uint8)+255, gsi_wait_s=0.1, no_capture=False, no_gsi=False)
    gsi = [r for r in res if r["name"]=="GSI"][0]
    assert gsi["status"]=="OK"
    assert "de_dust2" in gsi["detail"]

def test_preflight_gsi_fake_no_data(tmp_path):
    from cs2bot.preflight import run_preflight
    cfg = load_config()
    class FakeEmpty:
        def latest(self):
            return None
    res = run_preflight(cfg, gsi_server=FakeEmpty(), is_cs2_running_fn=lambda: True, cs2_has_insecure_fn=lambda: True, is_admin_fn=lambda: False, is_cs2_elevated_fn=lambda: False, focus_check=lambda: True, disk_usage_fn=lambda p: 10*1024**3, version_fn=lambda: {"python":"3.11","torch":None,"ultralytics":None,"openvino":None}, capture_grab_fn=lambda: __import__("numpy").zeros((720,1280,3), dtype=__import__("numpy").uint8)+255, gsi_wait_s=0.1, no_capture=False, no_gsi=False)
    gsi = [r for r in res if r["name"]=="GSI"][0]
    # sin datos => FALTA (no es import roto)
    assert gsi["status"]=="FALTA"
    assert "No llegaron datos" in gsi["detail"]

def test_preflight_gsi_import_roto(monkeypatch, tmp_path):
    from cs2bot import preflight
    cfg = load_config()
    # Simular import roto: hacer que el import de GSIServer lance
    original_import = __import__

    def fake_import(name, *args, **kwargs):
        if name == "cs2bot.gsi.server" or name.endswith("cs2bot.gsi.server"):
            raise ImportError("cannot import name 'GSIServer' from 'cs2bot.gsi' (simulado)")
        return original_import(name, *args, **kwargs)

    # más simple: monkeypatch el módulo para que el from falle: eliminarlo del sys.modules y hacer que falle
    import sys
    # parchear la función de verificación de import dentro de run_preflight haciendo que falle el import
    # Usamos monkeypatch sobre builtins.__import__
    import builtins
    real_import = builtins.__import__
    def patched(name, globals=None, locals=None, fromlist=(), level=0):
        if "cs2bot.gsi.server" in name:
            raise ImportError("cannot import name 'GSIServer' from 'cs2bot.gsi' (simulado)")
        return real_import(name, globals, locals, fromlist, level)
    monkeypatch.setattr(builtins, "__import__", patched)
    res = preflight.run_preflight(cfg, is_cs2_running_fn=lambda: True, cs2_has_insecure_fn=lambda: True, is_admin_fn=lambda: False, is_cs2_elevated_fn=lambda: False, focus_check=lambda: True, disk_usage_fn=lambda p: 10*1024**3, version_fn=lambda: {"python":"3.11","torch":None,"ultralytics":None,"openvino":None}, gsi_wait_s=0.1, no_capture=True, no_gsi=False)
    gsi = [r for r in res if r["name"]=="GSI"][0]
    assert gsi["status"]=="ALERTA"
    assert "No verificable" in gsi["detail"]
    assert "GSIServer" in gsi["detail"] or "simulado" in gsi["detail"]

def test_preflight_gsi_puerto_en_uso(tmp_path, monkeypatch):
    from cs2bot.preflight import run_preflight
    cfg = load_config()
    # Simular puerto en uso: monkeypatch GSIServer para que start lance OSError
    import cs2bot.gsi.server as srv_mod
    orig_cls = srv_mod.GSIServer
    class FakePortInUse:
        def __init__(self, cfg):
            pass
        def start(self):
            raise OSError(98, "Address already in use")
        def stop(self):
            pass
    monkeypatch.setattr(srv_mod, "GSIServer", FakePortInUse)
    # también parchear el import dentro de preflight que hace from cs2bot.gsi.server import GSIServer
    # al estar ya en sys.modules parcheado, funcionará
    res = run_preflight(cfg, is_cs2_running_fn=lambda: True, cs2_has_insecure_fn=lambda: True, is_admin_fn=lambda: False, is_cs2_elevated_fn=lambda: False, focus_check=lambda: True, disk_usage_fn=lambda p: 10*1024**3, version_fn=lambda: {"python":"3.11","torch":None,"ultralytics":None,"openvino":None}, gsi_wait_s=0.1, no_capture=True, no_gsi=False, gsi_server=None, gsi_latest_fn=None)
    gsi = [r for r in res if r["name"]=="GSI"][0]
    assert gsi["status"]=="ALERTA"
    assert "puerto en uso" in gsi["detail"].lower()

def test_walk_packages_imports():
    import pkgutil, cs2bot
    failures = []
    for mod in pkgutil.walk_packages(cs2bot.__path__, cs2bot.__name__ + "."):
        try:
            importlib.import_module(mod.name)
        except Exception as e:
            # ignorar dependencias opcionales faltantes como torch/ultralytics que son esperables en sandbox
            msg = str(e).lower()
            if any(x in msg for x in ["torch", "ultralytics", "openvino", "cv2", "libgl"]):
                continue
            failures.append(f"{mod.name}: {e}")
    assert not failures, "Imports rotos detectados:\n" + "\n".join(failures)
