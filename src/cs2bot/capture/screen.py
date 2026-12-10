"""Captura pasiva del monitor con mss y OpenCV."""

from __future__ import annotations

import threading
from types import TracebackType
from typing import Any

import cv2  # type: ignore[import-untyped]
import mss  # type: ignore[import-untyped]
import numpy as np
from numpy.typing import NDArray

from cs2bot.config import AppConfig


class CaptureError(Exception):
    """Error al inicializar o capturar la pantalla."""


class ScreenCapture:
    """Captura el monitor completo con mss.

    Las instancias de ``mss`` no son seguras entre threads, por lo que cada
    thread crea su propia instancia de forma perezosa en la primera llamada
    a :meth:`grab` (o a :attr:`monitor_size`). Se usa ``threading.local``
    para aislarlas.
    """

    def __init__(self, config: AppConfig) -> None:
        """Valida el índice de monitor y prepara la captura.

        Args:
            config: Configuración con ``capture.monitor``, ``width`` y ``height``.
        """
        self._monitor_index = int(config.capture.monitor)
        self._target_width = int(config.capture.width)
        self._target_height = int(config.capture.height)
        self._local = threading.local()
        self._validate_monitor_index()

    def _validate_monitor_index(self) -> None:
        """Valida que el monitor exista; si no, lanza CaptureError listando disponibles."""
        try:
            with mss.mss() as sct:
                monitors: list[dict[str, Any]] = sct.monitors  # type: ignore[attr-defined]
                available = list(range(len(monitors)))
                if self._monitor_index < 0 or self._monitor_index >= len(monitors):
                    raise CaptureError(
                        f"Monitor {self._monitor_index} no existe. "
                        f"Monitores disponibles: {available}"
                    )
        except CaptureError:
            raise
        except Exception as exc:
            raise CaptureError(f"No se pudo inicializar la captura de pantalla: {exc}") from exc

    def _get_mss(self) -> Any:
        """Obtiene (o crea) la instancia de mss del thread actual."""
        if hasattr(self._local, "mss"):
            return self._local.mss  # type: ignore[attr-defined]
        try:
            inst = mss.mss()
        except Exception as exc:
            raise CaptureError(f"No se pudo inicializar la captura de pantalla: {exc}") from exc
        # Validar índice también en este thread (por si monitors cambió)
        try:
            monitors: list[dict[str, Any]] = inst.monitors  # type: ignore[attr-defined]
        except Exception as exc:
            try:
                inst.close()
            except Exception:
                pass
            raise CaptureError(f"No se pudo listar monitores: {exc}") from exc
        if self._monitor_index < 0 or self._monitor_index >= len(monitors):
            available = list(range(len(monitors)))
            raise CaptureError(
                f"Monitor {self._monitor_index} no existe. "
                f"Monitores disponibles: {available}"
            )
        self._local.mss = inst  # type: ignore[attr-defined]
        return inst

    @property
    def monitor_size(self) -> tuple[int, int]:
        """Tamaño real del monitor (ancho, alto)."""
        sct = self._get_mss()
        mon = sct.monitors[self._monitor_index]  # type: ignore[index]
        return (int(mon["width"]), int(mon["height"]))

    def grab(self) -> NDArray[np.uint8]:
        """Captura un frame BGR uint8 de tamaño ``(height, width, 3)``."""
        sct = self._get_mss()
        monitor = sct.monitors[self._monitor_index]  # type: ignore[index]
        try:
            shot = sct.grab(monitor)  # type: ignore[attr-defined]
        except Exception as exc:
            raise CaptureError(f"Error al capturar la pantalla: {exc}") from exc

        # Convertir a BGRA uint8. El objeto de mss puede exponerse como
        # np.array(shot) (vía __array__) o como shot.bgra / shot.rgb.
        bgra: NDArray[np.uint8] | None = None
        try:
            arr = np.asarray(shot)
            if isinstance(arr, np.ndarray) and arr.ndim == 3:
                # mss suele devolver (h, w, 4) BGRA
                bgra = arr
        except Exception:
            bgra = None

        if bgra is None or bgra.ndim != 3 or bgra.shape[2] not in (3, 4):
            # Fallback: intentar desde atributos bgra / rgb / pixels
            try:
                # shot puede tener .bgra como bytes
                raw = getattr(shot, "bgra", None)
                if raw is not None:
                    h = int(monitor["height"])
                    w = int(monitor["width"])
                    bgra = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 4)
                else:
                    # último intento: .pixels o .rgb
                    raw2 = getattr(shot, "rgb", None) or getattr(shot, "pixels", None)
                    if raw2 is not None:
                        bgra = np.array(raw2, dtype=np.uint8)
            except Exception as exc:
                raise CaptureError(f"No se pudo decodificar el frame: {exc}") from exc

        if bgra is None:
            raise CaptureError("No se pudo decodificar el frame capturado")

        # Descartar canal alpha si existe
        if bgra.shape[2] == 4:
            bgr = bgra[:, :, :3]
        else:
            bgr = bgra

        bgr = np.ascontiguousarray(bgr, dtype=np.uint8)
        # Redimensionar si el monitor no coincide con el tamaño objetivo
        if bgr.shape[1] != self._target_width or bgr.shape[0] != self._target_height:
            bgr = cv2.resize(
                bgr,
                (self._target_width, self._target_height),
                interpolation=cv2.INTER_AREA,
            )

        return bgr  # type: ignore[return-value]

    def grab_roi(self, roi: list[float] | tuple[float, float, float, float]) -> "NDArray[np.uint8]":
        """Captura ROI en resolución nativa (mss grab region).

        roi fraccional [x0,y0,x1,y1] -> región monitor nativa, sin resize.
        Costo: mss solo captura región pequeña ~576x104 @1080p (ROI 0.30 ancho).
        No medible en sandbox (sin monitor), estimado ~2-5 ms.
        Con showpos_hz 5.0 => 10-25 ms/s. Frame agente ~156 ms @6.4 FPS => ~6-16% de 1 frame por segundo, <5% del segundo total.
        """
        sct = self._get_mss()
        mon = sct.monitors[self._monitor_index]  # type: ignore[index]
        mon_w = int(mon["width"])
        mon_h = int(mon["height"])
        x0, y0, x1, y1 = roi
        # clamp
        x0 = max(0.0, min(1.0, float(x0)))
        y0 = max(0.0, min(1.0, float(y0)))
        x1 = max(0.0, min(1.0, float(x1)))
        y1 = max(0.0, min(1.0, float(y1)))
        px = int(mon_w * x0)
        py = int(mon_h * y0)
        pw = int(mon_w * x1) - px
        ph = int(mon_h * y1) - py
        if pw <= 0 or ph <= 0:
            raise CaptureError(f"ROI inválida {roi} -> {pw}x{ph}")
        region = {"left": int(mon["left"]) + px, "top": int(mon["top"]) + py, "width": pw, "height": ph}
        try:
            shot = sct.grab(region)  # type: ignore[attr-defined]
        except Exception as exc:
            raise CaptureError(f"Error grab_roi {roi}: {exc}") from exc
        try:
            arr = np.asarray(shot)
            if arr.ndim == 3 and arr.shape[2] in (3, 4):
                bgra = arr
            else:
                raise ValueError("shot no es array 3D")
        except Exception:
            raw = getattr(shot, "bgra", None)
            if raw is not None:
                bgra = np.frombuffer(raw, dtype=np.uint8).reshape(ph, pw, 4)
            else:
                raise CaptureError("No se pudo decodificar grab_roi")
        if bgra.shape[2] == 4:
            bgr = bgra[:, :, :3]
        else:
            bgr = bgra
        return np.ascontiguousarray(bgr, dtype=np.uint8)  # type: ignore[return-value]

    def close(self) -> None:
        """Libera la instancia de mss del thread actual."""
        if hasattr(self._local, "mss"):
            try:
                self._local.mss.close()  # type: ignore[attr-defined]
            except Exception:
                pass
            try:
                del self._local.mss  # type: ignore[attr-defined]
            except Exception:
                pass

    def __enter__(self) -> ScreenCapture:
        """Soporte de context manager."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
