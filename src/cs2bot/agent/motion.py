"""Detección de atasco por diferencia entre frames (Bloque A + fix pared)."""

from __future__ import annotations

import time
from collections import deque

import numpy as np
from numpy.typing import NDArray
import cv2  # type: ignore


def _to_gray_small(frame: NDArray[np.uint8], target_w: int = 160, target_h: int = 90) -> NDArray[np.uint8]:
    """Convierte a gris y reduce a target (160x90)."""
    if frame.ndim == 3:
        g = frame.mean(axis=2).astype(np.uint8)
    else:
        g = frame
    # Usar cv2 si disponible para resize de calidad (evita ruido compresión)
    try:
        small = cv2.resize(g, (target_w, target_h), interpolation=cv2.INTER_AREA)
        return small
    except Exception:
        pass
    # Fallback: slicing uniforme
    h, w = g.shape[:2]
    # calcular pasos
    step_y = max(1, h // target_h)
    step_x = max(1, w // target_w)
    small = g[::step_y, ::step_x]
    # recortar/pad a tamaño exacto si queda distinto
    # tomar centro
    sh, sw = small.shape[:2]
    # Si es más grande, recortar
    if sh > target_h:
        small = small[:target_h, :]
    if sw > target_w:
        small = small[:, :target_w]
    return small


def _apply_ignore_mask(img: NDArray[np.uint8], ignore_zones: list[list[float]] | None, fill: int | None = None) -> NDArray[np.uint8]:
    """Enmascara ignore_zones poniéndolas a valor medio (no cuentan en diff)."""
    if not ignore_zones:
        return img
    h, w = img.shape[:2]
    # valor de relleno = media
    if fill is None:
        try:
            fill = int(img.mean())
        except Exception:
            fill = 128
    out = img.copy()
    for zx0, zy0, zx1, zy1 in ignore_zones:
        x0 = int(w * zx0)
        x1 = int(w * zx1)
        y0 = int(h * zy0)
        y1 = int(h * zy1)
        x0 = max(0, min(w, x0))
        x1 = max(0, min(w, x1))
        y0 = max(0, min(h, y0))
        y1 = max(0, min(h, y1))
        if x0 < x1 and y0 < y1:
            out[y0:y1, x0:x1] = fill
    return out


def frame_diff_metric(
    prev: NDArray[np.uint8],
    curr: NDArray[np.uint8],
    frame_w: int | None = None,
    frame_h: int | None = None,
    ignore_zones: list[list[float]] | None = None,
) -> float:
    """Diferencia media absoluta entre frames (corregido).

    - Gris + reducción a ~160x90 (reduce ruido compresión/animación arma).
    - Región central que excluye HUD y arma usando ignore_zones (si se pasan).
      Si no se pasan, usa recorte central 0.2-0.8,0.15-0.70 como fallback.
    - Calcula mean(|diff|) sobre imagen enmascarada.
    """
    if prev is None or curr is None:
        return float("inf")
    if prev.shape != curr.shape:
        return float("inf")
    try:
        # Reducir
        prev_s = _to_gray_small(prev, 160, 90)
        curr_s = _to_gray_small(curr, 160, 90)

        # Si hay ignore_zones, aplicar máscara en imagen pequeña (coordenadas normalizadas siguen valiendo)
        if ignore_zones:
            # Calcular media conjunta para relleno consistente entre ambos
            try:
                joint_mean = int((int(prev_s.mean()) + int(curr_s.mean())) // 2)
            except Exception:
                joint_mean = 128
            prev_s = _apply_ignore_mask(prev_s, ignore_zones, fill=joint_mean)
            curr_s = _apply_ignore_mask(curr_s, ignore_zones, fill=joint_mean)
        else:
            # fallback: recorte central sin HUD (0.2-0.8,0.15-0.70) ya está implícito en reducción,
            # pero hacemos recorte adicional en imagen pequeña para eliminar bordes
            h, w = prev_s.shape[:2]
            x0 = int(w * 0.05)
            x1 = int(w * 0.95)
            y0 = int(h * 0.05)
            y1 = int(h * 0.85)
            prev_s = prev_s[y0:y1, x0:x1]
            curr_s = curr_s[y0:y1, x0:x1]

        if prev_s.size == 0:
            return float("inf")
        diff = np.abs(prev_s.astype(np.int16) - curr_s.astype(np.int16))
        return float(diff.mean())
    except Exception:
        return float("inf")


def is_stuck(diff_history: list[float], thresh: float, stuck_frames: int) -> bool:
    """True si los últimos stuck_frames diffs están bajo umbral (legacy)."""
    if len(diff_history) < stuck_frames:
        return False
    recent = diff_history[-stuck_frames:]
    return all(d < thresh for d in recent)


class MotionBuffer:
    """Buffer para diff separado por ~0.3s (evita comparar frame a frame)."""

    def __init__(self, delay_s: float = 0.3, clock=time.monotonic):
        self.delay_s = delay_s
        self.clock = clock
        self._buf: deque[tuple[float, NDArray[np.uint8]]] = deque(maxlen=20)

    def push(self, frame: NDArray[np.uint8], t: float | None = None):
        if t is None:
            t = self.clock()
        # guardar copia
        try:
            c = frame.copy() if hasattr(frame, "copy") else frame
        except Exception:
            c = frame
        self._buf.append((t, c))

    def get_delayed(self, now: float | None = None) -> NDArray[np.uint8] | None:
        if not self._buf:
            return None
        if now is None:
            now = self.clock()
        target_t = now - self.delay_s
        # buscar frame más cercano a target_t
        best = None
        best_diff = float("inf")
        for ts, fr in self._buf:
            d = abs(ts - target_t)
            if d < best_diff:
                best_diff = d
                best = fr
        # si el más cercano está a > delay_s*2, no es válido (muy viejo)
        if best is None:
            return None
        return best

    def clear(self):
        self._buf.clear()
