"""Detección de atasco por diferencia entre frames (Bloque A)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def frame_diff_metric(
    prev: NDArray[np.uint8],
    curr: NDArray[np.uint8],
    frame_w: int | None = None,
    frame_h: int | None = None,
) -> float:
    """Diferencia media absoluta entre frames.

    - Convierte a gris (BGR -> luminancia simple).
    - Usa región central sin HUD para evitar ruido de HUD/viewmodel.
      Región central: recorta 20% bordes y excluye HUD inferior y viewmodel.
      Simplificado: toma centro 60% del frame (x 0.2-0.8, y 0.2-0.7).
    - Reduce a ~80x45 (rápido) y calcula mean(|diff|).
    """
    if prev is None or curr is None:
        return float("inf")
    if prev.shape != curr.shape:
        return float("inf")
    try:
        # convertir a gris: media de canales o fórmula simple
        if prev.ndim == 3:
            prev_g = prev.mean(axis=2).astype(np.uint8)
            curr_g = curr.mean(axis=2).astype(np.uint8)
        else:
            prev_g = prev
            curr_g = curr

        h, w = prev_g.shape[:2]
        # región central sin HUD: x 20%-80%, y 15%-70% (evita HUD inferior y barra superior)
        # Ajuste para no incluir zonas ignoradas típicas
        x0 = int(w * 0.2)
        x1 = int(w * 0.8)
        y0 = int(h * 0.15)
        y1 = int(h * 0.70)
        prev_crop = prev_g[y0:y1, x0:x1]
        curr_crop = curr_g[y0:y1, x0:x1]

        # reducir para velocidad: usar resize simple por slicing o cv2 si disponible
        # Sin cv2, hacer downsample con slicing
        # Target ~80x45 -> factor aprox
        # Si crops son pequeños ya, usar directo
        # Simple: tomar cada n-ésimo pixel
        if prev_crop.size == 0:
            return float("inf")
        # downsample a ~80 width
        target_w = 80
        step_x = max(1, prev_crop.shape[1] // target_w)
        step_y = max(1, prev_crop.shape[0] // 45)
        prev_small = prev_crop[::step_y, ::step_x]
        curr_small = curr_crop[::step_y, ::step_x]

        diff = np.abs(prev_small.astype(np.int16) - curr_small.astype(np.int16))
        return float(diff.mean())
    except Exception:
        return float("inf")


def is_stuck(diff_history: list[float], thresh: float, stuck_frames: int) -> bool:
    """True si los últimos stuck_frames diffs están bajo umbral."""
    if len(diff_history) < stuck_frames:
        return False
    recent = diff_history[-stuck_frames:]
    return all(d < thresh for d in recent)
