"""Fixture global para evitar que los tests abran ventanas reales."""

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
