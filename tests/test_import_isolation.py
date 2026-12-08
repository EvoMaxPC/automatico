"""Verifica que import cs2bot no traiga ultralytics/torch."""
import sys
import subprocess
import pathlib


def test_import_no_ultralytics():
    code = """
import sys
# limpiar
for mod in list(sys.modules.keys()):
    if 'ultralytics' in mod or mod == 'torch':
        del sys.modules[mod]
import cs2bot
import cs2bot.main
# verificar que no se haya importado
assert 'ultralytics' not in sys.modules, 'ultralytics importado prematuramente'
assert 'torch' not in sys.modules, 'torch importado prematuramente'
print('ok')
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr + result.stdout
    assert "ok" in result.stdout


def test_import_via_subprocess_main():
    # verificar que importar vision no trae ultralytics
    code = """
import sys
import cs2bot.vision.detector
import cs2bot.vision.training
assert 'ultralytics' not in sys.modules
assert 'torch' not in sys.modules
print('ok2')
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr + result.stdout
    assert "ok2" in result.stdout

