"""Estimación de giro por visión (modo sin posición) — 160x90 phaseCorrelate."""
from __future__ import annotations
import math
import cv2  # type: ignore
import numpy as np

def _prep_frame(frame, ignore_zones=None):
    # reducir a 160x90 gris
    try:
        small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
        if len(small.shape) == 3:
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        else:
            gray = small
        gray = gray.astype(np.float32)
        if ignore_zones:
            h, w = gray.shape
            # usar media para no crear bordes duros que rompen phaseCorrelate
            try:
                mean_val = float(gray.mean())
            except Exception:
                mean_val = 128.0
            for zx in ignore_zones:
                x0, y0, x1, y1 = zx
                ix0, iy0, ix1, iy1 = int(x0*w), int(y0*h), int(x1*w), int(y1*h)
                gray[iy0:iy1, ix0:ix1] = mean_val
        return gray
    except Exception:
        return None

def estimate_yaw_deg(prev_frame, curr_frame, counts_per_px, fov_h_deg, capture_width, ignore_zones=None):
    """Retorna (yaw_deg, confidence) o (None, 0) si no confiable."""
    try:
        a = _prep_frame(prev_frame, ignore_zones)
        b = _prep_frame(curr_frame, ignore_zones)
        if a is None or b is None:
            return None, 0.0
        # Hanning window
        try:
            hann = cv2.createHanningWindow((160,90), cv2.CV_32F)
            a = a * hann
            b = b * hann
        except Exception:
            pass
        shift, response = cv2.phaseCorrelate(a, b)
        dx = float(shift[0])  # horizontal shift in 160px space
        # convertir dx 160 -> captura width
        scale = capture_width / 160.0 if capture_width else 8
        dx_full = dx * scale
        # px_per_deg
        f_px = (capture_width/2) / math.tan(math.radians(fov_h_deg/2)) if fov_h_deg else 482
        px_per_deg = f_px * math.pi / 180.0 if f_px else 8.4
        yaw_deg = dx_full / px_per_deg if px_per_deg else 0
        # response baja => no confiable
        if response < 0.3:
            return None, float(response)
        # si dx muy chico, considerar 0
        return float(yaw_deg), float(response)
    except Exception:
        return None, 0.0
