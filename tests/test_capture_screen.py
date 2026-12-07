"""Tests de ScreenCapture con mss mockeado."""

from __future__ import annotations

import numpy as np
import pytest

from cs2bot.capture.screen import CaptureError, ScreenCapture
from cs2bot.config import load_config


class FakeShot:
    """Objeto que imita mss ScreenShot con BGRA."""

    def __init__(self, arr: np.ndarray) -> None:
        self._arr = arr

    def __array__(self, dtype=None, copy=None):  # type: ignore[no-untyped-def]
        if dtype is not None:
            return self._arr.astype(dtype, copy=False)
        return self._arr


class FakeMSS:
    """Doble de mss.mss con monitores fijos."""

    # monitor 0 = virtual, 1 = 1920x1080, 2 = 1280x720
    monitors = [
        {"left": 0, "top": 0, "width": 0, "height": 0},
        {"left": 0, "top": 0, "width": 1920, "height": 1080},
        {"left": 1920, "top": 0, "width": 1280, "height": 720},
    ]

    def __init__(self, *args, **kwargs) -> None:  # type: ignore[no-untyped-def]
        pass

    def __enter__(self):  # type: ignore[no-untyped-def]
        return self

    def __exit__(self, *args):  # type: ignore[no-untyped-def]
        pass

    def close(self) -> None:
        pass

    def grab(self, monitor):  # type: ignore[no-untyped-def]
        h = int(monitor["height"])
        w = int(monitor["width"])
        arr = np.zeros((h, w, 4), dtype=np.uint8)
        arr[:, :, 0] = 10  # B
        arr[:, :, 1] = 20  # G
        arr[:, :, 2] = 30  # R
        arr[:, :, 3] = 255  # A
        return FakeShot(arr)


def test_grab_shape_and_dtype(monkeypatch: pytest.MonkeyPatch) -> None:
    """grab() devuelve (h,w,3) BGR uint8 sin alpha."""
    monkeypatch.setattr("cs2bot.capture.screen.mss.mss", FakeMSS)
    monkeypatch.setattr("mss.mss", FakeMSS)

    cfg = load_config()
    # Usar monitor 2 que ya es 1280x720 (igual a target) -> sin resize
    cfg2 = cfg.model_copy(update={"capture": cfg.capture.model_copy(update={"monitor": 2})})

    with ScreenCapture(cfg2) as cap:
        frame = cap.grab()
        assert frame.shape == (720, 1280, 3)
        assert frame.dtype == np.uint8
        # No debe tener 4 canales
        assert frame.shape[2] == 3
        # Verificar que no es BGRA (alpha eliminado)
        assert frame[0, 0, 0] == 10
        assert frame[0, 0, 1] == 20
        assert frame[0, 0, 2] == 30


def test_grab_resizes_when_monitor_differs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Si el monitor es de otro tamaño, se redimensiona con INTER_AREA."""
    monkeypatch.setattr("cs2bot.capture.screen.mss.mss", FakeMSS)
    monkeypatch.setattr("mss.mss", FakeMSS)

    cfg = load_config()
    # Monitor 1 = 1920x1080, target 1280x720 -> debe redimensionar
    cfg2 = cfg.model_copy(update={"capture": cfg.capture.model_copy(update={"monitor": 1})})

    with ScreenCapture(cfg2) as cap:
        frame = cap.grab()
        # Siempre debe devolver el tamaño objetivo, no el del monitor
        assert frame.shape == (720, 1280, 3)
        assert frame.dtype == np.uint8
        # Tamaño de monitor real distinto
        assert cap.monitor_size == (1920, 1080)


def test_monitor_size_property(monkeypatch: pytest.MonkeyPatch) -> None:
    """monitor_size devuelve el tamaño real del monitor."""
    monkeypatch.setattr("cs2bot.capture.screen.mss.mss", FakeMSS)
    monkeypatch.setattr("mss.mss", FakeMSS)

    cfg = load_config()
    cfg2 = cfg.model_copy(update={"capture": cfg.capture.model_copy(update={"monitor": 1})})

    with ScreenCapture(cfg2) as cap:
        assert cap.monitor_size == (1920, 1080)


def test_capture_error_with_invalid_monitor(monkeypatch: pytest.MonkeyPatch) -> None:
    """Monitor inexistente lanza CaptureError con lista de disponibles."""
    monkeypatch.setattr("cs2bot.capture.screen.mss.mss", FakeMSS)
    monkeypatch.setattr("mss.mss", FakeMSS)

    cfg = load_config()
    cfg_bad = cfg.model_copy(update={"capture": cfg.capture.model_copy(update={"monitor": 99})})

    with pytest.raises(CaptureError) as exc_info:
        ScreenCapture(cfg_bad)

    msg = str(exc_info.value).lower()
    # Debe listar los monitores disponibles
    assert "99" in str(exc_info.value)
    assert "disponible" in msg
    # Verificar que menciona los índices 0,1,2
    assert "0" in str(exc_info.value)


def test_capture_error_message_lists_monitors(monkeypatch: pytest.MonkeyPatch) -> None:
    """El mensaje de error incluye explícitamente los índices disponibles."""
    monkeypatch.setattr("cs2bot.capture.screen.mss.mss", FakeMSS)
    monkeypatch.setattr("mss.mss", FakeMSS)

    cfg = load_config()
    cfg_bad = cfg.model_copy(update={"capture": cfg.capture.model_copy(update={"monitor": 50})})

    with pytest.raises(CaptureError) as exc_info:
        ScreenCapture(cfg_bad)

    msg = str(exc_info.value)
    # FakeMSS tiene 3 monitores (0,1,2)
    assert "[0, 1, 2]" in msg or "0, 1, 2" in msg
