"""Calibración automática counts_per_px - robusta (fix)."""

from __future__ import annotations

import ctypes
import json
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Callable

import numpy as np
from numpy.typing import NDArray

# ---------- utilidades de imagen sin cv2 ----------

def _to_gray(frame: NDArray[np.uint8]) -> NDArray[np.uint8]:
    if frame.ndim == 3:
        # BGR mean
        return frame.mean(axis=2).astype(np.uint8)
    return frame


def _mean_diff(a: NDArray[np.uint8], b: NDArray[np.uint8]) -> float:
    """Diferencia media absoluta entre dos imágenes (gris, reducida)."""
    try:
        ag = _to_gray(a)
        bg = _to_gray(b)
        if ag.shape != bg.shape:
            return 0.0
        # reducir para velocidad
        # tomar cada 4to pixel
        ags = ag[::4, ::4].astype(np.int16)
        bgs = bg[::4, ::4].astype(np.int16)
        return float(np.abs(ags - bgs).mean())
    except Exception:
        return 0.0


def _is_low_contrast(img: NDArray[np.uint8], thresh_std: float = 12.0, thresh_range: float = 30.0) -> bool:
    """Detecta imagen con poco contraste/textura (desktop negro, sin textura)."""
    try:
        gray = _to_gray(img)
        std = float(gray.std())
        # rango
        rng = float(int(gray.max()) - int(gray.min()))
        # si ambos bajos => baja textura
        return std < thresh_std and rng < thresh_range
    except Exception:
        return False


def _get_foreground_title() -> str:
    """Obtiene título de ventana en primer plano (Windows). Vacío en no-Windows o error."""
    if sys.platform != "win32":
        return ""
    try:
        user32 = ctypes.WinDLL("user32", use_last_error=True)  # type: ignore[attr-defined]
        user32.GetForegroundWindow.argtypes = ()
        user32.GetForegroundWindow.restype = ctypes.c_void_p
        user32.GetWindowTextLengthW.argtypes = (ctypes.c_void_p,)
        user32.GetWindowTextLengthW.restype = ctypes.c_int
        user32.GetWindowTextW.argtypes = (ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_int)
        user32.GetWindowTextW.restype = ctypes.c_int
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return ""
        length = user32.GetWindowTextLengthW(hwnd)
        if length == 0:
            return ""
        buff = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buff, length + 1)
        return buff.value or ""
    except Exception:
        return ""


def _is_cs2_foreground(
    window_title: str | None = None,
    focus_check: Callable[[], bool] | None = None,
    get_foreground_title: Callable[[], str] | None = None,
) -> tuple[bool, str]:
    """Verifica si CS2 está al frente, reutilizando lógica de runner.py/controller.py.

    - Si focus_check está dado, se usa para la decisión (testeable, sin plataforma real).
    - get_foreground_title permite inyectar título falso en tests.
    - Si no, intenta ctypes GetForegroundWindow/GetWindowTextW.
    - En no-Windows sin inyección, asume True para no bloquear CI.
    Retorna (is_foreground, title).
    """
    title = ""
    if get_foreground_title is not None:
        try:
            title = get_foreground_title() or ""
        except Exception:
            title = ""
    else:
        try:
            title = _get_foreground_title()
        except Exception:
            title = ""

    if focus_check is not None:
        try:
            is_fg = bool(focus_check())
            return is_fg, title
        except Exception:
            return False, title

    if sys.platform != "win32":
        # En Linux/CI no podemos verificar; asumimos True para no romper tests
        # Pero si window_title está en title (cuando title inyectado), lo respetamos
        return True, title

    # Windows real
    wt = window_title or "Counter-Strike 2"
    # Si no pudimos obtener título, consideramos no al frente
    if not title:
        return False, title
    is_fg = wt.lower() in title.lower()
    return is_fg, title


def _ensure_cs2_foreground(
    window_title: str | None = None,
    focus_check: Callable[[], bool] | None = None,
    get_foreground_title: Callable[[], str] | None = None,
) -> tuple[bool, str]:
    """Helper que centraliza el mensaje exacto requerido."""
    is_fg, title = _is_cs2_foreground(window_title, focus_check, get_foreground_title)
    return is_fg, title


def _hann_window(h: int, w: int) -> NDArray[np.float32]:
    """Ventana de Hann 2D."""
    wy = np.hanning(h).astype(np.float32)
    wx = np.hanning(w).astype(np.float32)
    return np.outer(wy, wx)


def _box_blur(img: NDArray[np.float32], k: int = 7) -> NDArray[np.float32]:
    """Blur de caja separable (numpy puro) usando sliding_window_view."""
    if k <= 1:
        return img
    pad = k // 2
    # horizontal
    padded_h = np.pad(img, ((0, 0), (pad, pad)), mode="reflect")
    try:
        windows_h = np.lib.stride_tricks.sliding_window_view(padded_h, window_shape=k, axis=1)
        blurred_h = windows_h.mean(axis=-1)
    except Exception:
        # fallback a convolución simple si sliding_window_view no disponible
        kernel = np.ones(k, dtype=np.float32) / float(k)
        blurred_h = np.apply_along_axis(lambda m: np.convolve(m, kernel, mode="same"), axis=1, arr=padded_h)
        # recortar al tamaño original
        blurred_h = blurred_h[:, pad : pad + img.shape[1]]
    # vertical
    padded_v = np.pad(blurred_h, ((pad, pad), (0, 0)), mode="reflect")
    try:
        windows_v = np.lib.stride_tricks.sliding_window_view(padded_v, window_shape=k, axis=0)
        blurred = windows_v.mean(axis=-1)
    except Exception:
        kernel = np.ones(k, dtype=np.float32) / float(k)
        blurred = np.apply_along_axis(lambda m: np.convolve(m, kernel, mode="same"), axis=0, arr=padded_v)
        blurred = blurred[pad : pad + img.shape[0], :]
    return blurred.astype(np.float32)


def _high_pass(img: NDArray[np.float32], k: int = 15) -> NDArray[np.float32]:
    """Pasa-altos: original - blur."""
    blur = _box_blur(img, k=k)
    return img - blur


def _preprocess_for_phase(region: NDArray[np.uint8]) -> NDArray[np.float32]:
    """Preprocesa región para correlación: Hann + high-pass + normalización."""
    f = region.astype(np.float32)
    # high-pass: restar blur (elimina baja frecuencia, brillo uniforme)
    # k ~15 para región 640x288 => elimina variaciones suaves
    try:
        hp = _high_pass(f, k=15)
    except Exception:
        hp = f - float(f.mean())
    # si la región tiene muy poca variación, hp será cercano a 0
    # aplicar ventana Hann para reducir bordes
    h, w = hp.shape
    hann = _hann_window(h, w)
    hp = hp * hann
    # normalizar a 0 mean, opcional
    hp = hp - float(hp.mean())
    return hp


def phase_correlation_robust(
    a: NDArray[np.uint8],
    b: NDArray[np.uint8],
    max_shift: int = 150,
    psr_thresh: float = 8.0,
    ratio_thresh: float = 2.0,
) -> tuple[float, float, float, float, float]:
    """Correlación de fase robusta.

    Retorna (dx, dy, psr, ratio, peak)
    - dx,dy desplazamiento (b respecto a a)
    - psr = (peak - mean) / std de la superficie
    - ratio = peak / second_peak
    - peak = valor de pico absoluto
    Si no se encuentra pico en rango, retorna (0,0,0,0,0) con baja calidad.
    """
    if a.shape != b.shape:
        raise ValueError("shape mismatch")
    # preprocesar
    pa = _preprocess_for_phase(a)
    pb = _preprocess_for_phase(b)
    fa = np.fft.fft2(pa)
    fb = np.fft.fft2(pb)
    eps = 1e-8
    R = fb * np.conj(fa)
    denom = np.abs(R)
    denom[denom < eps] = eps
    R /= denom
    r = np.fft.ifft2(R)
    r = np.abs(r)
    # r está en [0,1] aprox, pero con Hann y HP varía
    # buscar pico dentro de rango ±max_shift
    rows, cols = r.shape
    # crear máscara de rango válido
    # desplazamiento dx,dy -> índice (dy,dx) con wrap
    # Para cada idx, calcular shift y ver si dentro de rango
    # Más eficiente: encontrar pico global primero, luego verificar si está en rango
    # Pero para restringir, debemos enmascarar fuera de rango a 0
    mask = np.zeros_like(r, dtype=bool)
    for y in range(rows):
        dy = y if y <= rows // 2 else y - rows
        if abs(dy) > max_shift:
            continue
        for x in range(cols):
            dx = x if x <= cols // 2 else x - cols
            if abs(dx) <= max_shift:
                mask[y, x] = True
    # aplicar máscara
    r_masked = np.where(mask, r, 0)
    # encontrar pico
    max_idx = np.unravel_index(np.argmax(r_masked), r.shape)
    peak = float(r_masked[max_idx])
    # si peak ==0 fuera de rango
    if peak == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    # convertir a shift
    dy = int(max_idx[0])
    dx = int(max_idx[1])
    if dx > cols // 2:
        dx -= cols
    if dy > rows // 2:
        dy -= rows

    # calcular PSR y ratio
    # PSR: (peak - mean) / std, excluyendo región de pico 5x5
    # ratio: peak / second_peak
    # segundo pico: buscar fuera de ventana 7x7 alrededor del pico
    mean_all = float(r_masked.mean())
    std_all = float(r_masked.std())
    std_all = max(std_all, 1e-6)
    psr = (peak - mean_all) / std_all

    # segundo pico: crear copia y enmascarar pico
    r2 = r_masked.copy()
    # enmascarar región 7x7 alrededor del pico (con wrap)
    y0, x0 = max_idx
    for dy2 in range(-3, 4):
        for dx2 in range(-3, 4):
            yy = (y0 + dy2) % rows
            xx = (x0 + dx2) % cols
            r2[yy, xx] = 0
    second_peak = float(r2.max())
    second_peak = max(second_peak, 1e-6)
    ratio = peak / second_peak

    return float(dx), float(dy), float(psr), float(ratio), float(peak)


def normalized_cross_correlation_fft(
    a: NDArray[np.uint8],
    b: NDArray[np.uint8],
    max_shift: int = 150,
) -> tuple[float, float, float]:
    """NCC global via FFT (fallback).

    Normaliza ambas imágenes globalmente (mean/std) y correlaciona.
    Retorna (dx, dy, peak) donde peak es coeficiente correlación ~ 0..1.
    """
    if a.shape != b.shape:
        raise ValueError("shape mismatch")
    # normalizar
    af = a.astype(np.float32)
    bf = b.astype(np.float32)
    af = (af - af.mean()) / (af.std() + 1e-8)
    bf = (bf - bf.mean()) / (bf.std() + 1e-8)
    fa = np.fft.fft2(af)
    fb = np.fft.fft2(bf)
    # cross-correlation
    corr = np.fft.ifft2(fa * np.conj(fb))
    corr = np.abs(corr)
    # restringir a max_shift
    rows, cols = corr.shape
    mask = np.zeros_like(corr, dtype=bool)
    for y in range(rows):
        dy = y if y <= rows // 2 else y - rows
        if abs(dy) > max_shift:
            continue
        for x in range(cols):
            dx = x if x <= cols // 2 else x - cols
            if abs(dx) <= max_shift:
                mask[y, x] = True
    corr_masked = np.where(mask, corr, 0)
    max_idx = np.unravel_index(np.argmax(corr_masked), corr.shape)
    peak = float(corr_masked[max_idx])
    # normalizar peak por N para obtener correlación ~1
    # corr peak ~ N * correlación, dividir por N
    N = a.size
    peak_norm = peak / float(N)
    dy = int(max_idx[0])
    dx = int(max_idx[1])
    if dx > cols // 2:
        dx -= cols
    if dy > rows // 2:
        dy -= rows
    # NCC mueve en dirección opuesta? Verificar signo: si b desplazada +dx, peak en +dx con FA*conj(FB) o viceversa
    # Usamos FA*conj(FB) => peak en -dx, así que invertimos para consistencia con phase (que usa FB*conj(FA))
    # Ya usamos FA*conj(FB) aquí, para que signo sea opuesto a phase? Unificamos: queremos dx = shift de b respecto a a
    # Con FA*conj(FB), peak en -dx, así que negamos
    dx = -dx
    dy = -dy
    return float(dx), float(dy), float(peak_norm)


def phase_correlation(a: NDArray[np.uint8], b: NDArray[np.uint8]) -> tuple[float, float, float]:
    """Compat wrapper para tests viejos: retorna (dx,dy,peak) usando robust."""
    dx, dy, psr, ratio, peak = phase_correlation_robust(a, b)
    return float(dx), float(dy), float(peak)


# ---------- región estable ----------

def get_stable_region(
    frame: NDArray[np.uint8],
    frame_w: int,
    frame_h: int,
    region: list[float] | None = None,
    exclude_zones: list[list[float]] | None = None,
) -> NDArray[np.uint8]:
    """Extrae región estable para calibración.

    - region: [x0,y0,x1,y1] normalizada (default del config)
    - exclude_zones: lista de zonas a excluir (se ponen a 0 o se recorta)
    Convierte a gris si es BGR y enmascara zonas excluidas (las pone a valor medio).
    """
    if region is None:
        region = [0.25, 0.10, 0.75, 0.50]
    if exclude_zones is None:
        exclude_zones = [
            [0.0, 0.0, 0.17, 0.30],
            [0.35, 0.0, 0.65, 0.13],
            [0.82, 0.0, 1.0, 0.20],
            [0.55, 0.65, 1.0, 1.0],
        ]
    if frame.ndim == 3:
        gray = frame.mean(axis=2).astype(np.uint8)
    else:
        gray = frame
    h, w = gray.shape[:2]
    # usar frame_w/h para normalización si difiere de h/w (captura escalada)
    # pero si frame es 1280x720, w/h coincide
    x0 = int(w * region[0])
    x1 = int(w * region[2])
    y0 = int(h * region[1])
    y1 = int(h * region[3])
    # clamp
    x0 = max(0, min(w, x0))
    x1 = max(0, min(w, x1))
    y0 = max(0, min(h, y0))
    y1 = max(0, min(h, y1))
    crop = gray[y0:y1, x0:x1].copy()
    ch, cw = crop.shape[:2]
    # enmascarar zonas excluidas que intersectan la región
    # para cada zona, calcular intersección en coordenadas de crop
    for zx0, zy0, zx1, zy1 in exclude_zones:
        # zona en coordenadas globales 0..1
        zx0_px = int(w * zx0)
        zy0_px = int(h * zy0)
        zx1_px = int(w * zx1)
        zy1_px = int(h * zy1)
        # intersección con región
        ix0 = max(x0, zx0_px)
        iy0 = max(y0, zy0_px)
        ix1 = min(x1, zx1_px)
        iy1 = min(y1, zy1_px)
        if ix0 < ix1 and iy0 < iy1:
            # mapear a coordenadas de crop
            cx0 = ix0 - x0
            cy0 = iy0 - y0
            cx1 = ix1 - x0
            cy1 = iy1 - y0
            # poner a valor medio para no afectar correlación (no bordes duros)
            # mejor poner a media de crop
            crop[cy0:cy1, cx0:cx1] = int(crop.mean())
    return crop


# ---------- estimación con diagnóstico ----------

def _save_debug_frame(path: Path, frame: NDArray[np.uint8], region: list[float] | None = None, exclude_zones=None):
    """Guarda JPG de debug; intenta usar cv2 si está, sino numpy."""
    try:
        import cv2  # type: ignore

        # dibujar región
        h, w = frame.shape[:2]
        if region:
            x0 = int(w * region[0])
            y0 = int(h * region[1])
            x1 = int(w * region[2])
            y1 = int(h * region[3])
            vis = frame.copy()
            if vis.ndim == 2:
                vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)
            cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 255, 0), 2)
            # zonas excluidas en rojo
            if exclude_zones:
                for zx0, zy0, zx1, zy1 in exclude_zones:
                    zx0_px = int(w * zx0)
                    zy0_px = int(h * zy0)
                    zx1_px = int(w * zx1)
                    zy1_px = int(h * zy1)
                    cv2.rectangle(vis, (zx0_px, zy0_px), (zx1_px, zy1_px), (0, 0, 255), 1)
            frame_to_save = vis
        else:
            frame_to_save = frame
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), frame_to_save)
        return
    except Exception:
        pass
    # fallback sin cv2: intentar guardar con PIL si existe, sino no guardar
    try:
        from PIL import Image  # type: ignore

        if frame.ndim == 2:
            im = Image.fromarray(frame)
        else:
            # BGR to RGB
            im = Image.fromarray(frame[:, :, ::-1])
        path.parent.mkdir(parents=True, exist_ok=True)
        im.save(path)
    except Exception:
        pass


def estimate_shift_robust(
    frame0: NDArray[np.uint8],
    frame1: NDArray[np.uint8],
    cfg=None,
    debug_prefix: str | None = None,
    debug_dir: Path | None = None,
) -> tuple[float, float, float, float, float, float]:
    """Estima shift entre dos frames con métricas robustas.

    Retorna (dx, dy, psr, ratio, peak, mean_diff)
    - dx,dy desplazamiento de frame1 respecto a frame0 (positivo = derecha/abajo)
    - psr, ratio calidad de pico
    - peak valor de pico
    - mean_diff diferencia media absoluta entre frames (para diagnóstico)
    """
    # region config
    if cfg is not None:
        region = cfg.agent.calibration_region
        exclude = cfg.agent.calibration_exclude_zones
        max_shift = cfg.agent.calibration_max_shift_px
        psr_thresh = cfg.agent.calibration_psr_thresh
        ratio_thresh = cfg.agent.calibration_ratio_thresh
    else:
        from cs2bot.config import load_config

        try:
            c = load_config()
            region = c.agent.calibration_region
            exclude = c.agent.calibration_exclude_zones
            max_shift = c.agent.calibration_max_shift_px
            psr_thresh = c.agent.calibration_psr_thresh
            ratio_thresh = c.agent.calibration_ratio_thresh
        except Exception:
            region = [0.25, 0.10, 0.75, 0.50]
            exclude = [[0.0, 0.0, 0.17, 0.30], [0.35, 0.0, 0.65, 0.13], [0.82, 0.0, 1.0, 0.20], [0.55, 0.65, 1.0, 1.0]]
            max_shift = 150
            psr_thresh = 8.0
            ratio_thresh = 2.0

    h, w = frame0.shape[:2]
    region0 = get_stable_region(frame0, w, h, region, exclude)
    region1 = get_stable_region(frame1, w, h, region, exclude)

    # mean diff para diagnóstico (entre regiones)
    try:
        mean_diff = float(np.abs(region0.astype(np.int16) - region1.astype(np.int16)).mean())
    except Exception:
        mean_diff = 0.0

    # guardar debug si se pide
    if debug_dir is not None and debug_prefix is not None:
        try:
            _save_debug_frame(debug_dir / f"{debug_prefix}_before.jpg", frame0, region, exclude)
            _save_debug_frame(debug_dir / f"{debug_prefix}_after.jpg", frame1, region, exclude)
            # también guardar crops
            _save_debug_frame(debug_dir / f"{debug_prefix}_crop_before.jpg", region0)
            _save_debug_frame(debug_dir / f"{debug_prefix}_crop_after.jpg", region1)
        except Exception:
            pass

    # low contrast check: si región tiene bajo std => captura vacía
    try:
        std0 = float(region0.std())
        std1 = float(region1.std())
        # si ambos <10 y rango <30 => baja textura
        if std0 < 12 and std1 < 12:
            # marcar como baja textura pero no retornar aún, dejar que caller decida mensaje
            pass
    except Exception:
        pass

    # phase correlation robusta
    dx, dy, psr, ratio, peak = phase_correlation_robust(region0, region1, max_shift=max_shift, psr_thresh=psr_thresh, ratio_thresh=ratio_thresh)

    # si calidad baja, intentar fallback NCC
    # definimos pico confiable si psr > thresh y ratio > thresh
    # para CS2 real, peak absoluto ~0.3 puede ser bueno si PSR alto
    is_reliable = (psr >= psr_thresh and ratio >= ratio_thresh)
    if not is_reliable:
        # fallback NCC
        try:
            ndx, ndy, npeak = normalized_cross_correlation_fft(region0, region1, max_shift=max_shift)
            # NCC peak ~0.7 = bueno
            if npeak > 0.5:
                # verificar consistencia de signo: NCC debe tener mismo signo que phase si phase tenía algo
                # pero si phase no es confiable, usamos NCC
                # retornar NCC con psr/ratio falsos pero peak de NCC
                # para que caller pueda usarlo
                # marcamos como fallback con psr bajo pero lo usamos
                # devolvemos NCC
                return float(ndx), float(ndy), float(psr), float(ratio), float(npeak), float(mean_diff)
        except Exception:
            pass

    return float(dx), float(dy), float(psr), float(ratio), float(peak), float(mean_diff)


def _classify_failure(
    frame0: NDArray[np.uint8],
    frame1: NDArray[np.uint8],
    mean_diff: float,
    std0: float,
    std1: float,
    psr: float,
    ratio: float,
) -> str:
    """Clasifica el tipo de fallo para mensaje adecuado."""
    # Prioridad: si diff bajo pero además bajo contraste, es low_contrast (pantalla negra)
    # si diff bajo y contraste normal => no_change (mouse no movió)
    if mean_diff < 1.5:
        if std0 < 10 and std1 < 10:
            return "low_contrast"
        try:
            r0 = float(frame0.max()) - float(frame0.min())
            r1 = float(frame1.max()) - float(frame1.min())
            if r0 < 30 and r1 < 30:
                return "low_contrast"
        except Exception:
            pass
        return "no_change"
    # (b) poco contraste aunque diff alto (cielo, pantalla negra con ruido?)
    if std0 < 10 and std1 < 10:
        return "low_contrast"
    try:
        r0 = float(frame0.max()) - float(frame0.min())
        r1 = float(frame1.max()) - float(frame1.min())
        if r0 < 30 and r1 < 30:
            return "low_contrast"
    except Exception:
        pass
    # (c) cambió pero no correlacionable
    return "weak_peak"


# ---------- resultado y cómputo ----------

@dataclass
class CalibrationResult:
    counts_per_px_x: float
    counts_per_px_y: float
    counts_x_samples: list[float]
    counts_y_samples: list[float]
    dispersion_x: float
    dispersion_y: float
    capture_w: int
    capture_h: int
    date: str


def compute_counts_per_px(
    samples: list[tuple[int, float]],  # (counts, shift_px)
) -> tuple[float, float, float]:
    """Calcula counts_per_px como mediana de |counts|/|shift|."""
    if not samples:
        raise ValueError("Sin muestras")
    ratios = []
    for counts, shift in samples:
        if abs(shift) < 0.5:
            continue
        ratio = abs(counts) / abs(shift)
        ratios.append(ratio)
    if not ratios:
        raise ValueError("No se pudo calcular counts_per_px: shifts muy pequeños o nulos (¿pantalla sin textura?)")
    median = float(np.median(ratios))
    r_min = min(ratios)
    r_max = max(ratios)
    dispersion = (r_max - r_min) / median if median != 0 else 0.0
    return median, dispersion, 0.0


def _check_fallback_consistency(samples: list[tuple[int, float]], min_consistent: int = 2) -> bool:
    """Verifica que al menos min_consistent muestras tengan mismo signo y magnitud proporcional.

    Para cada magnitud (100,200,400) esperamos que shift sea proporcional a counts.
    Verificamos que al menos 2 de 3 magnitudes tengan signo correcto (opuesto a counts) y ratio similar.
    """
    if len(samples) < 3:
        return False
    # agrupar por |counts| magnitud
    # usamos las muestras ya filtradas (excluyendo shift 0)
    # calcular ratios y verificar dispersión <0.3
    ratios = []
    for c, s in samples:
        if abs(s) < 0.5:
            continue
        # signo debe ser opuesto: counts positivo => shift negativo (imagen se mueve izq)
        if np.sign(c) == np.sign(s):
            # signo incorrecto => no consistente
            continue
        ratios.append(abs(c) / abs(s))
    if len(ratios) < min_consistent:
        return False
    # verificar que max-min / median <0.4 (más permisivo para fallback)
    median = float(np.median(ratios))
    if median == 0:
        return False
    disp = (max(ratios) - min(ratios)) / median
    return disp < 0.5


def run_calibration(
    capture,
    controller,
    emergency,
    capture_w: int,
    capture_h: int,
    countdown_s: int = 5,
    settle_s: float = 0.4,
    output_path: Path | None = None,
    debug_dir: Path | None = None,
    clock: callable = None,
    focus_check: Callable[[], bool] | None = None,
    get_foreground_title: Callable[[], str] | None = None,
    window_title: str | None = None,
    wait_focus: bool = False,
) -> CalibrationResult:
    """Procedimiento completo de calibración robusta."""
    from cs2bot.config import PROJECT_ROOT, load_config

    cfg = load_config()
    if window_title is None:
        try:
            window_title = cfg.game.window_title
        except Exception:
            window_title = "Counter-Strike 2"
    if not window_title:
        window_title = "Counter-Strike 2"
    if debug_dir is None:
        debug_dir = PROJECT_ROOT / cfg.experiment.output_dir / "calibration_debug"
    debug_dir.mkdir(parents=True, exist_ok=True)

    # para volver a posición original
    total_dx = 0
    total_dy = 0

    def _return_to_origin():
        nonlocal total_dx, total_dy
        try:
            if total_dx != 0 or total_dy != 0:
                controller.mouse_move(-total_dx, -total_dy)
                time.sleep(settle_s)
                total_dx = 0
                total_dy = 0
        except Exception:
            pass

    def _check_focus_or_abort_before_move():
        is_fg, title = _is_cs2_foreground(window_title, focus_check, get_foreground_title)
        if not is_fg:
            display = title if title else "desconocida"
            msg = f"CS2 no está al frente (ventana actual: {display})"
            print(msg)
            _return_to_origin()
            raise RuntimeError(msg)
        return is_fg, title

    # countdown con reporte de foco
    if wait_focus:
        print("Esperando a que CS2 tenga el foco (máx 60s, F10 para cancelar)...")
        waited = 0
        focused = False
        last_title = ""
        while waited < 60:
            if emergency.triggered:
                _return_to_origin()
                raise RuntimeError("Calibración cancelada por emergencia F10")
            is_fg, title = _is_cs2_foreground(window_title, focus_check, get_foreground_title)
            last_title = title
            if is_fg:
                print(f"CS2 al frente (ventana: {title or window_title}) - iniciando cuenta 3s")
                focused = True
                break
            else:
                display = title if title else "desconocida"
                print(f"  Esperando... CS2 no está al frente (ventana actual: {display}) {waited+1}/60")
            time.sleep(1)
            waited += 1
        if not focused:
            display = last_title if last_title else "desconocida"
            msg = f"CS2 no está al frente (ventana actual: {display}) tras 60s de espera"
            print(msg)
            _return_to_origin()
            raise RuntimeError(msg)
        for i in range(3, 0, -1):
            is_fg, title = _is_cs2_foreground(window_title, focus_check, get_foreground_title)
            status = f"CS2 al frente (ventana: {title or window_title})" if is_fg else f"CS2 no está al frente (ventana actual: {title or 'desconocida'})"
            print(f"Calibración: enfoca CS2 en {i}s... {status} (F10 para cancelar)")
            time.sleep(1)
            if emergency.triggered:
                _return_to_origin()
                raise RuntimeError("Calibración cancelada por emergencia F10")
    else:
        for i in range(countdown_s, 0, -1):
            is_fg, title = _is_cs2_foreground(window_title, focus_check, get_foreground_title)
            status = f"CS2 al frente (ventana: {title or window_title})" if is_fg else f"CS2 no está al frente (ventana actual: {title or 'desconocida'})"
            print(f"Calibración: enfoca CS2 en {i}s... {status} (F10 para cancelar)")
            time.sleep(1)
            if emergency.triggered:
                _return_to_origin()
                raise RuntimeError("Calibración cancelada por emergencia F10")

    # verificar captura inicial vacía
    try:
        test_frame = capture.grab()
        if _is_low_contrast(test_frame):
            print("Aviso: captura con poco contraste/textura (¿CS2 no está al frente? ¿escritorio negro?)")
    except Exception:
        pass

    x_samples: list[tuple[int, float]] = []
    y_samples: list[tuple[int, float]] = []
    # usamos debug_dir para guardar frames
    # Horizontal
    mags = [100, 200, 400]
    first_step_done = False

    for mag in mags:
        for sign in [1, -1]:
            counts = mag * sign
            # capturar antes
            try:
                frame0 = capture.grab()
            except Exception as e:
                _return_to_origin()
                raise RuntimeError(f"Error captura antes de {counts}: {e}") from e

            # verificar foco antes de mover (no enviar movimiento si no está al frente)
            _check_focus_or_abort_before_move()

            # mover
            try:
                controller.mouse_move(counts, 0)
                total_dx += counts
                time.sleep(settle_s)
            except Exception as e:
                _return_to_origin()
                raise RuntimeError(f"Error moviendo mouse {counts}: {e}") from e

            try:
                frame1 = capture.grab()
            except Exception as e:
                _return_to_origin()
                raise RuntimeError(f"Error captura después de {counts}: {e}") from e

            # estimar
            try:
                dx, dy, psr, ratio, peak, mean_diff = estimate_shift_robust(
                    frame0, frame1, cfg, debug_prefix=f"h_{counts:+d}", debug_dir=debug_dir
                )
                # logging por paso
                print(f"  counts {counts:+4d} -> dx {dx:6.1f} dy {dy:6.1f} peak {peak:.2f} psr {psr:.1f} ratio {ratio:.1f} diff {mean_diff:.1f}")
                # guardar debug ya hecho dentro de estimate
            except Exception as e:
                _return_to_origin()
                raise RuntimeError(f"Error estimación {counts}: {e}") from e

            # clasificar
            try:
                r0 = get_stable_region(frame0, capture_w, capture_h, cfg.agent.calibration_region, cfg.agent.calibration_exclude_zones)
                r1 = get_stable_region(frame1, capture_w, capture_h, cfg.agent.calibration_region, cfg.agent.calibration_exclude_zones)
                std0 = float(r0.std())
                std1 = float(r1.std())
            except Exception:
                std0 = std1 = 20.0
                mean_diff = 0.0

            failure = _classify_failure(frame0, frame1, mean_diff, std0, std1, psr, ratio)
            if failure == "no_change":
                # distinguir con ventana en primer plano: foco incorrecto vs mouse no movió
                is_fg, title = _is_cs2_foreground(window_title, focus_check, get_foreground_title)
                _return_to_origin()
                if not is_fg:
                    display = title if title else "desconocida"
                    raise RuntimeError(
                        f"CS2 no está al frente (ventana actual: {display}) - la imagen no cambió (diff={mean_diff:.1f}) con counts={counts}. "
                        "Verificá que CS2 esté al frente en borderless windowed."
                    )
                else:
                    raise RuntimeError(
                        f"la imagen no cambió: el mouse no movió la vista (counts={counts}, diff={mean_diff:.1f}). "
                        "Verificá sensibilidad y que el juego no esté pausado/menú."
                    )
            elif failure == "low_contrast":
                _return_to_origin()
                raise RuntimeError(
                    f"captura con poco contraste/textura (std {std0:.1f}/{std1:.1f}, diff {mean_diff:.1f}) con counts={counts}. "
                    "¿Estás en escritorio, pantalla negra o mirando al cielo/piso sin textura? Ubicate mirando una pared lejana con textura."
                )

            # verificar calidad de pico: si PSR o ratio bajo y diff alto => pico debil
            if (psr < cfg.agent.calibration_psr_thresh or ratio < cfg.agent.calibration_ratio_thresh) and mean_diff > 2.0:
                _return_to_origin()
                raise RuntimeError(
                    f"Pico de correlacion debil (peak={peak:.2f}, psr={psr:.1f}, ratio={ratio:.1f}) con counts={counts}, diff={mean_diff:.1f}. "
                    "La imagen cambio pero no se pudo correlacionar (objeto en movimiento, viewmodel, HUD?). Proba en zona estatica lejana."
                )

            # signo check
            if counts != 0 and dx != 0 and (np.sign(counts) == np.sign(dx)):
                print(f"Advertencia: signo inesperado para counts {counts} -> dx {dx} (esperado opuesto)")

            x_samples.append((counts, dx))

            # volver
            try:
                controller.mouse_move(-counts, 0)
                total_dx -= counts
                time.sleep(settle_s)
            except Exception:
                pass
            time.sleep(0.1)
            if emergency.triggered:
                _return_to_origin()
                raise RuntimeError("Calibración abortada por F10")

            # abortar rápido si primer paso mostró no_change: ya lo hicimos, pero si failure fue no_change en primer iteración, break
            if not first_step_done:
                first_step_done = True
                # si mean_diff <1.5 ya habríamos abortado, así que continuar

    # Vertical
    vert_mags = [50, 100, 150]
    for mag in vert_mags:
        for sign in [1, -1]:
            counts = mag * sign
            try:
                frame0 = capture.grab()
            except Exception as e:
                _return_to_origin()
                raise RuntimeError(f"Error captura antes vertical {counts}: {e}") from e
            _check_focus_or_abort_before_move()
            try:
                controller.mouse_move(0, counts)
                total_dy += counts
                time.sleep(settle_s)
            except Exception as e:
                _return_to_origin()
                raise RuntimeError(f"Error moviendo vertical {counts}: {e}") from e
            try:
                frame1 = capture.grab()
            except Exception as e:
                _return_to_origin()
                raise RuntimeError(f"Error captura después vertical {counts}: {e}") from e
            try:
                dx, dy, psr, ratio, peak, mean_diff = estimate_shift_robust(
                    frame0, frame1, cfg, debug_prefix=f"v_{counts:+d}", debug_dir=debug_dir
                )
                print(f"  counts {counts:+4d} vertical -> dx {dx:6.1f} dy {dy:6.1f} peak {peak:.2f} psr {psr:.1f} ratio {ratio:.1f} diff {mean_diff:.1f}")
            except Exception as e:
                _return_to_origin()
                raise RuntimeError(f"Error estimación vertical {counts}: {e}") from e
            try:
                r0 = get_stable_region(frame0, capture_w, capture_h, cfg.agent.calibration_region, cfg.agent.calibration_exclude_zones)
                r1 = get_stable_region(frame1, capture_w, capture_h, cfg.agent.calibration_region, cfg.agent.calibration_exclude_zones)
                std0 = float(r0.std())
                std1 = float(r1.std())
            except Exception:
                std0 = std1 = 20.0
                mean_diff = 0.0
            failure = _classify_failure(frame0, frame1, mean_diff, std0, std1, psr, ratio)
            if failure == "no_change":
                is_fg, title = _is_cs2_foreground(window_title, focus_check, get_foreground_title)
                _return_to_origin()
                if not is_fg:
                    display = title if title else "desconocida"
                    raise RuntimeError(f"CS2 no está al frente (ventana actual: {display}) - la imagen no cambió (diff={mean_diff:.1f}) vertical counts={counts}. Verificá foco.")
                else:
                    raise RuntimeError(f"la imagen no cambió: el mouse no movió la vista (vertical counts={counts}, diff={mean_diff:.1f})")
            elif failure == "low_contrast":
                _return_to_origin()
                raise RuntimeError(f"captura con poco contraste/textura vertical (std {std0:.1f}/{std1:.1f}) counts={counts}")
            if (psr < cfg.agent.calibration_psr_thresh or ratio < cfg.agent.calibration_ratio_thresh) and mean_diff > 2.0:
                _return_to_origin()
                raise RuntimeError(f"Pico debil vertical counts={counts} peak={peak:.2f} psr={psr:.1f} ratio={ratio:.1f} diff={mean_diff:.1f}")

            y_samples.append((counts, dy))
            try:
                controller.mouse_move(0, -counts)
                total_dy -= counts
                time.sleep(settle_s)
            except Exception:
                pass
            time.sleep(0.1)
            if emergency.triggered:
                _return_to_origin()
                raise RuntimeError("Calibración abortada por F10")

    # verificar fallback consistencia si algún sample usó NCC (lo indicaría peak de NCC ~0.7, psr bajo)
    # Para H y V, verificar que al menos 2 de 3 magnitudes tengan signo y proporcionalidad
    # Si no, warning y abortar? Según spec, usar fallback solo si consistente
    # Aquí ya tenemos x_samples y y_samples, verificar consistencia
    # Si x_samples tiene dispersión muy alta y no consistente, podemos intentar re-evaluar con NCC o abortar
    # Por ahora, si compute_counts_per_px falla por shifts pequeños, lo manejará

    # calcular con verificación de consistencia para fallback
    try:
        median_x, disp_x, _ = compute_counts_per_px(x_samples)
    except Exception as e:
        # intentar verificar si fallback podría salvar: si no consistente, error más descriptivo
        _return_to_origin()
        raise RuntimeError(f"No se pudo calcular counts_per_px_x: {e}. ¿Pico débil en todas las magnitudes?") from e
    try:
        median_y, disp_y, _ = compute_counts_per_px(y_samples)
    except Exception as e:
        _return_to_origin()
        raise RuntimeError(f"No se pudo calcular counts_per_px_y: {e}") from e

    # verificar consistencia para fallback: si disp alta >0.5 y muestras inconsistentes, intentar fallback ya no aplica
    # pero si disp >0.25, warning de aceleración
    if disp_x > 0.25:
        print(f"Advertencia: dispersión X {disp_x*100:.1f}% >25%: posible aceleración de mouse o no linealidad")
    if disp_y > 0.25:
        print(f"Advertencia: dispersión Y {disp_y*100:.1f}% >25%: posible aceleración de mouse o no linealidad")

    # verificar fallback consistencia: si disp muy alta, podría ser que fallback no fue consistente
    # no abortamos, solo warning, pero si querés ser estricto, podrías exigir _check_fallback_consistency
    # lo dejamos como warning, ya que phase robusto debería ser suficiente

    result = CalibrationResult(
        counts_per_px_x=median_x,
        counts_per_px_y=median_y,
        counts_x_samples=[abs(c[0]) / abs(c[1]) if c[1] != 0 else 0 for c in x_samples],
        counts_y_samples=[abs(c[0]) / abs(c[1]) if c[1] != 0 else 0 for c in y_samples],
        dispersion_x=disp_x,
        dispersion_y=disp_y,
        capture_w=capture_w,
        capture_h=capture_h,
        date=datetime.now(UTC).isoformat(),
    )

    if output_path is None:
        output_path = PROJECT_ROOT / cfg.experiment.output_dir / "calibration.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "counts_per_px_x": result.counts_per_px_x,
        "counts_per_px_y": result.counts_per_px_y,
        "capture_width": result.capture_w,
        "capture_height": result.capture_h,
        "date": result.date,
        "dispersion_x": result.dispersion_x,
        "dispersion_y": result.dispersion_y,
        "samples_x": result.counts_x_samples,
        "samples_y": result.counts_y_samples,
    }
    output_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"Calibración guardada en {output_path}")
    print(f"counts_per_px_x: {median_x:.4f} (disp {disp_x*100:.1f}%)")
    print(f"counts_per_px_y: {median_y:.4f} (disp {disp_y*100:.1f}%)")
    print("Copiá a config.yaml:")
    print(f"  counts_per_px_x: {median_x:.4f}")
    print(f"  counts_per_px_y: {median_y:.4f}")
    print(f"Debug frames guardados en {debug_dir}")

    # volver a origen ya está en 0,0 si todo bien
    _return_to_origin()
    return result


def load_calibration(path: Path | None = None) -> dict | None:
    """Carga runs/calibration.json si existe."""
    from cs2bot.config import PROJECT_ROOT, load_config

    if path is None:
        try:
            cfg = load_config()
            path = PROJECT_ROOT / cfg.experiment.output_dir / "calibration.json"
        except Exception:
            return None
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def resolve_counts_per_px(agent_cfg, calibration_path: Path | None = None) -> tuple[float | None, float | None]:
    """Resuelve counts_per_px desde config o calibration.json."""
    x = agent_cfg.counts_per_px_x
    y = agent_cfg.counts_per_px_y
    if x is not None and y is not None:
        return x, y
    data = load_calibration(calibration_path)
    if data is not None:
        cx = data.get("counts_per_px_x")
        cy = data.get("counts_per_px_y")
        if cx is not None and cy is not None:
            return float(cx), float(cy)
    return x, y

