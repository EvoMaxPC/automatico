"""Calibración automática counts_per_px (Bloque B)."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
from numpy.typing import NDArray


def phase_correlation(
    a: NDArray[np.uint8],
    b: NDArray[np.uint8],
) -> tuple[float, float, float]:
    """Estima desplazamiento (dx, dy) entre a y b por correlación de fase.

    a,b deben ser 2D grayscale uint8 mismo tamaño.
    Retorna (dx, dy, peak_value) donde peak_value es valor de pico normalizado 0..1.
    Si pico débil (<0.15) se considera no confiable.
    Desplazamiento positivo dx significa que b está desplazado a la derecha respecto a a.
    """
    if a.shape != b.shape:
        raise ValueError("Imágenes deben tener mismo tamaño")
    # convertir a float
    fa = np.fft.fft2(a.astype(np.float32))
    fb = np.fft.fft2(b.astype(np.float32))
    # cross-power spectrum
    # R = FB * conj(FA) / |...| para que dx positivo = b desplazada a derecha
    eps = 1e-8
    R = fb * np.conj(fa)
    denom = np.abs(R)
    denom[denom < eps] = eps
    R /= denom
    r = np.fft.ifft2(R)
    r = np.abs(r)
    # buscar pico
    max_idx = np.unravel_index(np.argmax(r), r.shape)
    peak = float(r[max_idx])
    # normalizar peak por tamaño? r ya es entre 0..1 aprox, pero depende de energía
    # peak ideal =1, débil <0.2
    # r sum? Para robustez, peak ya es valor absoluto max
    # convertir pico a coordenadas con wrap-around
    rows, cols = r.shape
    dy = int(max_idx[0])
    dx = int(max_idx[1])
    # ajustar por wrap: si > cols/2, desplazamiento negativo
    if dx > cols // 2:
        dx -= cols
    if dy > rows // 2:
        dy -= rows
    # Nota: fase correlación da desplazamiento de a respecto a b? Verificamos con test sintético
    # Si b está desplazado +10 a derecha, el pico estará en dx=10
    # Nuestra fórmula FA*conj(FB) da ese resultado
    return float(dx), float(dy), peak


def get_stable_region(
    frame: NDArray[np.uint8],
    frame_w: int,
    frame_h: int,
) -> NDArray[np.uint8]:
    """Extrae región estable para calibración.

    Zona central superior excluyendo HUD, viewmodel y mira.
    Usa x 0.25-0.75, y 0.10-0.50 (evita HUD inferior, viewmodel, mira central pequeña).
    Convierte a gris si es BGR.
    """
    if frame.ndim == 3:
        gray = frame.mean(axis=2).astype(np.uint8)
    else:
        gray = frame
    h, w = gray.shape[:2]
    x0 = int(w * 0.25)
    x1 = int(w * 0.75)
    y0 = int(h * 0.10)
    y1 = int(h * 0.50)
    # evitar mira central: excluir pequeño rect 5% alrededor de crosshair
    # pero para calibración no es crítico, dejamos región completa
    return gray[y0:y1, x0:x1]


def estimate_shift_for_counts(
    capture,
    controller,
    dx_counts: int,
    dy_counts: int,
    settle_s: float = 0.4,
    clock: Callable[[], float] = time.monotonic,
) -> tuple[float, float, float]:
    """Captura, mueve, espera, captura y estima shift.

    Retorna (shift_x_px, shift_y_px, peak)
    """
    # captura inicial
    frame0 = capture.grab()
    # enviar movimiento
    if dx_counts != 0 or dy_counts != 0:
        controller.mouse_move(dx_counts, dy_counts)
        # esperar estable
        time.sleep(settle_s)
    frame1 = capture.grab()
    # extraer región estable
    # usar tamaño real del frame para recorte proporcional
    # Obtener W/H del frame (asume 1280x720 pero puede variar)
    h, w = frame0.shape[:2]
    region0 = get_stable_region(frame0, w, h)
    region1 = get_stable_region(frame1, w, h)
    dx, dy, peak = phase_correlation(region0, region1)
    # Nota: mover mouse +dx a derecha hace que imagen se desplace a izquierda (dx negativo)
    # Para calibración queremos relación counts -> px de imagen
    # Si mouse +100 a derecha, el escenario se mueve -X píxeles
    # Entonces counts_per_px = counts / |shift|
    # Mantenemos signo para verificar, pero magnitud es lo que importa
    return dx, dy, peak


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
    """Calcula counts_per_px como mediana de |counts|/|shift|.

    samples: lista de (counts, shift) donde shift es desplazamiento medido.
    Retorna (median, dispersion, linearity_warning)
    dispersion = (max - min) / median
    """
    if not samples:
        raise ValueError("Sin muestras")
    ratios = []
    for counts, shift in samples:
        if abs(shift) < 0.5:
            # shift muy pequeño, ignorar o error
            continue
        ratio = abs(counts) / abs(shift)
        ratios.append(ratio)
    if not ratios:
        raise ValueError("No se pudo calcular counts_per_px: shifts muy pequeños o nulos (¿pantalla sin textura?)")
    median = float(np.median(ratios))
    # dispersión entre magnitudes: std/mean o (max-min)/median
    r_min = min(ratios)
    r_max = max(ratios)
    dispersion = (r_max - r_min) / median if median != 0 else 0.0
    return median, dispersion, 0.0


def run_calibration(
    capture,
    controller,
    emergency,
    capture_w: int,
    capture_h: int,
    countdown_s: int = 5,
    settle_s: float = 0.4,
    output_path: Path | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> CalibrationResult:
    """Procedimiento completo de calibración.

    - Cuenta atrás
    - Para cada D en [100,200,400] y negativos: mide shift horizontal y vertical
    - Calcula medianas y dispersión
    - Guarda en runs/calibration.json
    """
    # countdown
    for i in range(countdown_s, 0, -1):
        print(f"Calibración: enfoca CS2 en {i}s... (F10 para cancelar)")
        time.sleep(1)
        if emergency.triggered:
            raise RuntimeError("Calibración cancelada por emergencia F10")

    # verificar emergencia activa
    # probar captura inicial para aviso si vacía
    try:
        test_frame = capture.grab()
        if float(np.std(test_frame)) < 10.0:
            print("Aviso: captura parece vacía, ¿está CS2 al frente?")
    except Exception:
        pass

    # samples
    x_samples: list[tuple[int, float]] = []
    y_samples: list[tuple[int, float]] = []
    # magnitudes
    mags = [100, 200, 400]

    # Horizontal: probar positivo y negativo
    for mag in mags:
        for sign in [1, -1]:
            counts = mag * sign
            # medir shift
            try:
                dx, dy, peak = estimate_shift_for_counts(capture, controller, counts, 0, settle_s, clock)
            except Exception as e:
                raise RuntimeError(f"Error en medición horizontal {counts}: {e}") from e
            if peak < 0.15:
                raise RuntimeError(
                    f"Pico de correlación débil (peak={peak:.2f}) con counts={counts}. "
                    "¿Escenario sin textura, pantalla negra o escritorio? Ubicate mirando una pared lejana con textura y repetí."
                )
            # dx es shift en x, debería ser opuesto a counts
            # si counts positivo (derecha), dx negativo
            # guardamos magnitud absoluta
            # validar que signo sea opuesto (si no, warning de posible error)
            if counts != 0 and dx != 0 and (np.sign(counts) == np.sign(dx)):
                print(f"Advertencia: signo inesperado para counts {counts} -> dx {dx}")
            x_samples.append((counts, dx))
            # volver a posición original
            try:
                controller.mouse_move(-counts, 0)
                time.sleep(settle_s)
            except Exception:
                pass
            # pequeño delay entre pruebas
            time.sleep(0.1)
            if emergency.triggered:
                raise RuntimeError("Calibración abortada por F10")

    # Vertical: usar magnitudes más chicas para no mirar techo/piso
    vert_mags = [50, 100, 150]
    for mag in vert_mags:
        for sign in [1, -1]:
            counts = mag * sign
            try:
                dx, dy, peak = estimate_shift_for_counts(capture, controller, 0, counts, settle_s, clock)
            except Exception as e:
                raise RuntimeError(f"Error en medición vertical {counts}: {e}") from e
            if peak < 0.15:
                raise RuntimeError(f"Pico débil vertical counts={counts} peak={peak:.2f}")
            y_samples.append((counts, dy))
            try:
                controller.mouse_move(0, -counts)
                time.sleep(settle_s)
            except Exception:
                pass
            time.sleep(0.1)
            if emergency.triggered:
                raise RuntimeError("Calibración abortada por F10")

    # calcular
    median_x, disp_x, _ = compute_counts_per_px(x_samples)
    median_y, disp_y, _ = compute_counts_per_px(y_samples)

    if disp_x > 0.25:
        print(f"Advertencia: dispersión X {disp_x*100:.1f}% >25%: posible aceleración de mouse o no linealidad")
    if disp_y > 0.25:
        print(f"Advertencia: dispersión Y {disp_y*100:.1f}% >25%: posible aceleración de mouse o no linealidad")

    result = CalibrationResult(
        counts_per_px_x=median_x,
        counts_per_px_y=median_y,
        counts_x_samples=[abs(c[0]) / abs(c[1]) if c[1] != 0 else 0 for c in x_samples],
        counts_y_samples=[abs(c[0]) / abs(c[1]) if c[1] != 0 else 0 for c in y_samples],
        dispersion_x=disp_x,
        dispersion_y=disp_y,
        capture_w=capture_w,
        capture_h=capture_h,
        date=datetime.now(timezone.utc).isoformat(),
    )

    # guardar
    if output_path is None:
        from cs2bot.config import PROJECT_ROOT, load_config

        cfg = load_config()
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
    """Resuelve counts_per_px desde config o calibration.json.

    Si agent_cfg tiene valores no-null, los usa.
    Si son null, intenta cargar calibration.json.
    Retorna (x, y) o (None, None) si no hay.
    """
    x = agent_cfg.counts_per_px_x
    y = agent_cfg.counts_per_px_y
    if x is not None and y is not None:
        return x, y
    data = load_calibration(calibration_path)
    if data is not None:
        cx = data.get("counts_per_px_x")
        cy = data.get("counts_per_px_y")
        if cx is not None and cy is not None:
            # validar que calibración coincida con resolución actual?
            return float(cx), float(cy)
    return x, y
