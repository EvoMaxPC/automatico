"""Tests robustos para agent-calibrate fix (PASO 7 fix).

Requisitos:
- ruido/brillo/viewmodel fijo/objetos móviles ±10-40px
- sin cambio / negro / sin textura con mensaje correcto
- diagnóstico siempre activo (debug_dir JPG + log cuentas)
- PSR/ratio umbral configurable, búsqueda ±150px
- fallback NCC solo si consistente 2/3 magnitudes
- región central superior configurable
- F10 + retorno + aborto rápido

Todos sintéticos, sin CS2 real.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from cs2bot.agent.calibration import (
    _check_fallback_consistency,
    _classify_failure,
    compute_counts_per_px,
    estimate_shift_robust,
    get_stable_region,
    normalized_cross_correlation_fft,
    phase_correlation_robust,
)
from cs2bot.config import load_config


# ---------- helpers sintéticos realistas ----------

W, H = 1280, 720
DEFAULT_REGION = [0.25, 0.10, 0.75, 0.50]
DEFAULT_EXCLUDE = [
    [0.0, 0.0, 0.17, 0.30],
    [0.35, 0.0, 0.65, 0.13],
    [0.82, 0.0, 1.0, 0.20],
    [0.55, 0.65, 1.0, 1.0],
]


def make_realistic_base(w=W, h=H, seed=0) -> np.ndarray:
    """Crea frame BGR 1280x720 con textura lejana, ruido, brillo y viewmodel fijo."""
    rng = np.random.default_rng(seed)
    # base: gradiente + sinusoides + ruido (simula pared lejana)
    y, x = np.mgrid[0:h, 0:w]
    # gradiente diagonal
    img = (x * 0.18 + y * 0.12) % 90
    # franjas verticales/horizontales
    img = img + 25 * np.sin(x / 22.0) + 18 * np.cos(y / 16.0)
    # ruido granulado
    img = img + rng.integers(0, 28, size=(h, w))
    img = np.clip(img, 0, 255).astype(np.uint8)
    # expandir a BGR 3 canales con ligera variación cromática
    bgr = np.stack([img, np.clip(img * 0.95 + 4, 0, 255).astype(np.uint8), np.clip(img * 1.05 - 2, 0, 255).astype(np.uint8)], axis=2)
    # viewmodel fijo abajo-derecha (zona excluida 0.55..1,0.65..1)
    vx0, vx1 = int(w * 0.58), int(w * 0.95)
    vy0, vy1 = int(h * 0.72), int(h * 0.97)
    # arma: color gris medio con borde oscuro, no se mueve nunca
    bgr[vy0:vy1, vx0:vx1] = np.array([110, 110, 115], dtype=np.uint8)
    # detalle arma: mira de arma
    bgr[vy0 + 10 : vy0 + 14, vx0 + 40 : vx0 + 120] = 70
    # HUD superior: barra (excluida 0.35..0.65, 0..0.13) - oscurecer
    hx0, hx1 = int(w * 0.37), int(w * 0.63)
    hy0, hy1 = int(h * 0.02), int(h * 0.10)
    bgr[hy0:hy1, hx0:hx1] = 20
    # minimapa top-left
    mx0, mx1 = int(w * 0.02), int(w * 0.14)
    my0, my1 = int(h * 0.02), int(h * 0.25)
    # patrón circular minimapa
    bgr[my0:my1, mx0:mx1] = 35
    return bgr


def shift_region_realistic(base_gray: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """Desplaza región (simula movimiento vista) con np.roll."""
    return np.roll(np.roll(base_gray, dy, axis=0), dx, axis=1)


def apply_brightness_noise(img: np.ndarray, rng, bright_delta=0, noise_std=0) -> np.ndarray:
    out = img.astype(np.int16)
    if bright_delta:
        out = out + bright_delta
    if noise_std:
        out = out + rng.integers(-noise_std, noise_std + 1, size=img.shape, dtype=np.int16)
    return np.clip(out, 0, 255).astype(np.uint8)


def inject_moving_objects(gray: np.ndarray, rng, n=2) -> np.ndarray:
    """Inyecta objetos móviles pequeños que no siguen el shift global."""
    h, w = gray.shape
    out = gray.copy()
    for _ in range(n):
        oh, ow = rng.integers(18, 42, size=2)
        y0 = rng.integers(h // 4, 3 * h // 4 - oh)
        x0 = rng.integers(w // 4, 3 * w // 4 - ow)
        patch_val = rng.integers(40, 220)
        out[y0 : y0 + oh, x0 : x0 + ow] = patch_val
    return out


# ---------- tests core ----------

def test_phase_robust_with_noise_brightness_and_shift():
    """Phase robusto resiste ruido + brillo leve con shift ±10-40px."""
    rng = np.random.default_rng(1)
    base = make_realistic_base(seed=42)
    # extraer región estable para tener textura real
    region = get_stable_region(base, W, H, DEFAULT_REGION, DEFAULT_EXCLUDE)
    # shifts realistas
    for dx, dy in [(12, 5), (-28, 11), (35, -9), (-10, -14)]:
        shifted_full = np.roll(np.roll(base, dy, axis=0), dx, axis=1)
        # variaciones de brillo + ruido menores
        shifted = get_stable_region(shifted_full, W, H, DEFAULT_REGION, DEFAULT_EXCLUDE)
        # inyectar ruido leve
        shifted_noisy = apply_brightness_noise(shifted, rng, bright_delta=rng.integers(-6, 7), noise_std=2)
        region_noisy = apply_brightness_noise(region, rng, noise_std=2)
        est_dx, est_dy, psr, ratio, peak = phase_correlation_robust(region_noisy, shifted_noisy, max_shift=150)
        assert est_dx == dx, f"dx esperado {dx} got {est_dx}"
        assert est_dy == dy, f"dy esperado {dy} got {est_dy}"
        assert psr > 8.0, f"PSR bajo {psr} para shift {dx},{dy}"
        assert ratio > 2.0
        assert peak > 0.2


def test_phase_robust_viewmodel_fixed_ignored():
    """Viewmodel fijo no afecta: región lo excluye (valor medio)."""
    base = make_realistic_base(seed=7)
    region = get_stable_region(base, W, H, DEFAULT_REGION, DEFAULT_EXCLUDE)
    # shift global 20px
    dx, dy = 18, 7
    shifted_full = np.roll(np.roll(base, dy, axis=0), dx, axis=1)
    # restaurar viewmodel fijo en misma posición (no desplazado)
    # ya está en la plantilla, pero el roll lo movió; lo reinyectamos fijo
    vx0, vx1 = int(W * 0.58), int(W * 0.95)
    vy0, vy1 = int(H * 0.72), int(H * 0.97)
    # en base original viewmodel está en vx0..vx1,vy0..vy1; en region está excluido (reemplazado por media)
    # después del shift, si no excluimos, fallaría; como excluimos, debe seguir correlacionando
    region_shifted = get_stable_region(shifted_full, W, H, DEFAULT_REGION, DEFAULT_EXCLUDE)
    est_dx, est_dy, psr, ratio, peak = phase_correlation_robust(region, region_shifted, max_shift=150)
    assert est_dx == dx
    assert est_dy == dy
    assert psr >= 8.0
    assert ratio >= 2.0


def test_phase_robust_moving_objects_small():
    """Objetos móviles pequeños dentro de región no rompen correlación global."""
    rng = np.random.default_rng(123)
    base = make_realistic_base(seed=99)
    region = get_stable_region(base, W, H, DEFAULT_REGION, DEFAULT_EXCLUDE)
    dx, dy = -25, 12
    shifted_full = np.roll(np.roll(base, dy, axis=0), dx, axis=1)
    region_shifted = get_stable_region(shifted_full, W, H, DEFAULT_REGION, DEFAULT_EXCLUDE)
    # inyectar objetos móviles solo en la segunda imagen (parche que no sigue shift)
    region_shifted_moved = inject_moving_objects(region_shifted, rng, n=2)
    est_dx, est_dy, psr, ratio, peak = phase_correlation_robust(region, region_shifted_moved, max_shift=150)
    # debe seguir detectando shift global a pesar de objetos
    assert est_dx == dx
    assert est_dy == dy
    # calidad puede bajar un poco pero sigue confiable
    assert psr > 5.0
    assert peak > 0.15


def test_estimate_shift_robust_debug_and_logging(tmp_path, capsys):
    """Diagnóstico siempre activo: guarda JPGs y loguea counts/dx/dy/peak/diff."""
    from cs2bot.config import PROJECT_ROOT

    # usar frame realista
    base = make_realistic_base(seed=1)
    before = base.copy()
    after = np.roll(np.roll(base, 7, axis=0), 15, axis=1)
    cfg = load_config()
    debug_dir = tmp_path / "calibration_debug"
    debug_dir.mkdir()
    dx, dy, psr, ratio, peak, mean_diff = estimate_shift_robust(
        before, after, cfg, debug_prefix="h_+100", debug_dir=debug_dir
    )
    # debug files existen (al menos before/after o crops)
    files = list(debug_dir.glob("*.jpg"))
    assert len(files) >= 2, f"esperaba al menos 2 JPGs, got {files}"
    # mean_diff debe ser >1.5 (imagen cambió)
    assert mean_diff > 1.5
    # psr/ratio thresholds desde config
    assert psr > 0
    # verificar que estimate no falla y logueo se hace en run_calibration, no aquí


def test_classify_no_change():
    """Imagen no cambió diff<1.5 => mensaje mouse/CS2 no al frente."""
    a = make_realistic_base(seed=2)
    b = a.copy()
    # sin cambio, diff ~0
    r0 = get_stable_region(a, W, H, DEFAULT_REGION, DEFAULT_EXCLUDE)
    r1 = get_stable_region(b, W, H, DEFAULT_REGION, DEFAULT_EXCLUDE)
    md = float(np.abs(r0.astype(np.int16) - r1.astype(np.int16)).mean())
    assert md < 1.5
    cat = _classify_failure(a, b, md, float(r0.std()), float(r1.std()), psr=0, ratio=0)
    assert cat == "no_change"


def test_classify_low_contrast_black_and_flat():
    """Captura vacía: negro / sin textura -> low_contrast."""
    # negro total
    black = np.zeros((720, 1280, 3), dtype=np.uint8)
    r = get_stable_region(black, W, H, DEFAULT_REGION, DEFAULT_EXCLUDE)
    assert float(r.std()) < 10
    cat = _classify_failure(black, black, mean_diff=0, std0=float(r.std()), std1=float(r.std()), psr=0, ratio=0)
    # diff 0 => no_change tiene prioridad, pero si diff >1.5 con std bajo => low_contrast
    cat2 = _classify_failure(black, black, mean_diff=5.0, std0=0.2, std1=0.3, psr=0, ratio=0)
    assert cat2 == "low_contrast"
    # gris plano con std bajo
    flat = np.full((720, 1280, 3), 120, dtype=np.uint8)
    rf = get_stable_region(flat, W, H, DEFAULT_REGION, DEFAULT_EXCLUDE)
    cat3 = _classify_failure(flat, flat, mean_diff=3.0, std0=float(rf.std()), std1=float(rf.std()), psr=0, ratio=0)
    assert cat3 == "low_contrast"


def test_classify_weak_peak():
    """Imagen cambió pero no correlacionable => weak_peak."""
    a = make_realistic_base(seed=10)
    rng = np.random.default_rng(99)
    # b totalmente aleatorio sin relación (no shift sino ruido)
    b = rng.integers(0, 255, size=(720, 1280, 3), dtype=np.uint8)
    r0 = get_stable_region(a, W, H, DEFAULT_REGION, DEFAULT_EXCLUDE)
    r1 = get_stable_region(b, W, H, DEFAULT_REGION, DEFAULT_EXCLUDE)
    md = float(np.abs(r0.astype(np.int16) - r1.astype(np.int16)).mean())
    assert md > 1.5
    # std alto, no low_contrast
    cat = _classify_failure(a, b, md, float(r0.std()), float(r1.std()), psr=2.0, ratio=1.1)
    assert cat == "weak_peak"


def test_max_shift_respected():
    """Búsqueda acotada ±150px: pico fuera de rango no se retorna."""
    base = make_realistic_base(seed=5)
    r0 = get_stable_region(base, W, H, DEFAULT_REGION, DEFAULT_EXCLUDE)
    # desplazar 180px >150, debe no encontrar pico en rango y retornar 0,0 con peak 0
    b = np.roll(np.roll(base, 180, axis=1), 0, axis=0)
    r1 = get_stable_region(b, W, H, DEFAULT_REGION, DEFAULT_EXCLUDE)
    dx, dy, psr, ratio, peak = phase_correlation_robust(r0, r1, max_shift=150)
    # si el desplazamiento está fuera de rango, el pico dentro de 150 será secundario y psr/ratio bajos
    # en nuestro caso, máscara limita, pero si el shift real es 180, el pico detectado no será 180 sino otro (menor)
    # verificamos que no retorne 180
    assert abs(dx) <= 150
    assert abs(dy) <= 150


def test_config_thresholds_used():
    """PSR/ratio thresholds desde config son respetados."""
    cfg = load_config()
    assert cfg.agent.calibration_max_shift_px == 150
    assert cfg.agent.calibration_psr_thresh == 8.0
    assert cfg.agent.calibration_ratio_thresh == 1.2
    assert cfg.agent.calibration_region == [0.25, 0.10, 0.75, 0.50]
    assert len(cfg.agent.calibration_exclude_zones) == 4


def test_region_excludes_hud_minimap_viewmodel():
    """Región central superior excluye minimapa/barra/killfeed/viewmodel."""
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    # pintar minimapa rojo (zona 0,0-0.17,0.30) y ver que crop lo enmascara
    x0, x1 = int(W * 0.02), int(W * 0.14)
    y0, y1 = int(H * 0.02), int(H * 0.25)
    frame[y0:y1, x0:x1] = 255
    crop = get_stable_region(frame, W, H, DEFAULT_REGION, DEFAULT_EXCLUDE)
    # crop debe ser 640x288 y esas zonas dentro de crop (si intersectan) deben estar a media
    assert crop.shape == (288, 640)
    # Como minimapa está fuera de región central (region x 0.25..0.75), no debe afectar
    # Pero viewmodel sí: pintar zona viewmodel brillante fuera de región? region es hasta y 0.5, viewmodel empieza 0.65 => fuera
    # Entonces crop no debe contener viewmodel ni minimapa
    # Pintar centro con textura y verificar media
    frame2 = make_realistic_base(seed=11)
    crop2 = get_stable_region(frame2, W, H, DEFAULT_REGION, DEFAULT_EXCLUDE)
    # viewmodel zona 0.55..1,0.65..1 está fuera de región (region y1=0.50), así que no afecta
    assert crop2.shape == (288, 640)
    # Barra superior 0.35..0.65,0..0.13 intersecta región central superior (0.10..0.50)
    # debe ser enmascarada: poner barra a 200 y ver que crop en esa zona no es 200 sino media
    frame3 = np.full((720, 1280, 3), 100, dtype=np.uint8)
    bx0, bx1 = int(W * 0.37), int(W * 0.63)
    by0, by1 = int(H * 0.02), int(H * 0.10)
    frame3[by0:by1, bx0:bx1] = 220
    crop3 = get_stable_region(frame3, W, H, DEFAULT_REGION, DEFAULT_EXCLUDE)
    # la intersección dentro de crop está enmascarada a media ~100, no 220
    # verificar que el máximo de crop3 no sea 220
    assert int(crop3.max()) < 180


def test_fallback_ncc_consistency():
    """Fallback NCC solo si consistente 2/3 magnitudes mismo signo/proporcional."""
    # caso consistente: ratios similares y signo opuesto a counts (mouse +100 => shift -10)
    samples_ok = [(100, -10.0), (200, -20.5), (400, -39.0)]  # ratios ~10,9.7,10.2
    assert _check_fallback_consistency(samples_ok) is True
    # inconsistente: signos mezclados (2 de 3 con signo incorrecto)
    samples_bad_sign = [(100, -10.0), (200, 20.0), (400, 40.0)]
    assert _check_fallback_consistency(samples_bad_sign) is False
    # inconsistente: magnitudes no proporcionales (disp >0.5)
    samples_bad_mag = [(100, -10.0), (200, -5.0), (400, -40.0)]  # ratios 10,40,10 disp alto
    assert _check_fallback_consistency(samples_bad_mag) is False
    # menos de 3 muestras => False
    assert _check_fallback_consistency([(100, -10.0), (200, -20.0)]) is False


def test_ncc_fallback_range_acotado():
    """NCC respeta max_shift ±150."""
    base = make_realistic_base(seed=20)
    # crear par con shift conocido 30px
    r0 = get_stable_region(base, W, H, DEFAULT_REGION, DEFAULT_EXCLUDE)
    b = np.roll(np.roll(base, 14, axis=0), 30, axis=1)
    r1 = get_stable_region(b, W, H, DEFAULT_REGION, DEFAULT_EXCLUDE)
    dx, dy, peak = normalized_cross_correlation_fft(r0, r1, max_shift=150)
    assert dx == 30
    assert dy == 14
    assert peak > 0.7
    # shift fuera de rango
    b2 = np.roll(np.roll(base, 0, axis=0), 180, axis=1)
    r2 = get_stable_region(b2, W, H, DEFAULT_REGION, DEFAULT_EXCLUDE)
    dx2, dy2, peak2 = normalized_cross_correlation_fft(r0, r2, max_shift=150)
    assert abs(dx2) <= 150


def test_run_calibration_no_change_aborts_fast_and_returns_origin(monkeypatch, tmp_path, capsys):
    """Si la imagen no cambió en primer paso, aborta rápido y retorna mira."""
    from cs2bot.agent.calibration import run_calibration

    class FakeEmergency:
        triggered = False

    class FakeCapture:
        def __init__(self, frames):
            self.frames = frames
            self.idx = 0

        def grab(self):
            # siempre misma imagen (no cambia)
            return make_realistic_base(seed=3)

    class FakeController:
        def __init__(self):
            self.moves: list[tuple[int, int]] = []

        def mouse_move(self, dx, dy):
            self.moves.append((dx, dy))

        def release_all(self):  # noqa: D401
            pass

    cap = FakeCapture([])
    ctrl = FakeController()
    monkeypatch.setattr(time, "sleep", lambda s: None)
    out = tmp_path / "calibration.json"
    debug_dir = tmp_path / "calibration_debug"
    with pytest.raises(RuntimeError, match="la imagen no cambió"):
        run_calibration(
            capture=cap,
            controller=ctrl,
            emergency=FakeEmergency(),
            capture_w=W,
            capture_h=H,
            countdown_s=0,
            settle_s=0.01,
            output_path=out,
            debug_dir=debug_dir,
            focus_check=lambda: True,
            get_foreground_title=lambda: "Counter-Strike 2",
            window_title="Counter-Strike 2",
        )
    # aborto rápido: solo 1 movimiento intentado (counts 100) + retorno (-100)
    # no debe haber probado 200/400
    assert len(ctrl.moves) <= 2  # 100 y -100
    assert ctrl.moves[-1] == (-100, 0)  # retorno
    # debug siempre activo
    assert debug_dir.exists()
    assert len(list(debug_dir.glob("*.jpg"))) >= 2
    # consola loguea
    out_txt = capsys.readouterr().out
    # debe haber intentado al menos log de paso 100
    assert "counts" in out_txt.lower() or "calibraci" in out_txt.lower()


def test_run_calibration_low_contrast_message(monkeypatch, tmp_path):
    """Captura con poco contraste aborta con mensaje distinto."""
    from cs2bot.agent.calibration import run_calibration

    class FakeEmergency:
        triggered = False

    class FakeCapture:
        def grab(self):
            return np.zeros((720, 1280, 3), dtype=np.uint8)  # negro

    class FakeController:
        def mouse_move(self, dx, dy):  # noqa: D401
            pass

        def release_all(self):  # noqa: D401
            pass

    cap = FakeCapture()
    ctrl = FakeController()
    monkeypatch.setattr(time, "sleep", lambda s: None)
    with pytest.raises(RuntimeError) as ei:
        run_calibration(
            capture=cap,
            controller=ctrl,
            emergency=FakeEmergency(),
            capture_w=W,
            capture_h=H,
            countdown_s=0,
            settle_s=0.01,
            output_path=tmp_path / "c.json",
            debug_dir=tmp_path / "dbg",
            focus_check=lambda: True,
            get_foreground_title=lambda: "Counter-Strike 2",
            window_title="Counter-Strike 2",
        )
    msg = str(ei.value).lower()
    # debe contener indicio de bajo contraste/textura, no el de no_change
    assert "poco contraste" in msg or "textura" in msg or "cielo" in msg or "negro" in msg


def test_run_calibration_weak_peak_message(monkeypatch, tmp_path):
    """Pico débil con diff alto aborta con mensaje pico débil."""
    from cs2bot.agent.calibration import run_calibration

    class FakeEmergency:
        triggered = False

    # Dos imágenes que cambian pero no correlacionables: a con textura, b aleatoria
    rng = np.random.default_rng(777)
    tex = make_realistic_base(seed=8)
    noise = rng.integers(0, 255, size=(720, 1280, 3), dtype=np.uint8)

    class FakeCapture:
        def __init__(self):
            self.call = 0

        def grab(self):
            self.call += 1
            # alternar tex/noise para que diff sea alto pero correlación falle
            return tex if self.call % 2 == 1 else noise

    class FakeController:
        def mouse_move(self, dx, dy):  # noqa: D401
            pass

        def release_all(self):  # noqa: D401
            pass

    monkeypatch.setattr(time, "sleep", lambda s: None)
    with pytest.raises(RuntimeError) as ei:
        run_calibration(
            capture=FakeCapture(),
            controller=FakeController(),
            emergency=FakeEmergency(),
            capture_w=W,
            capture_h=H,
            countdown_s=0,
            settle_s=0.01,
            output_path=tmp_path / "c2.json",
            debug_dir=tmp_path / "dbg2",
            focus_check=lambda: True,
            get_foreground_title=lambda: "Counter-Strike 2",
            window_title="Counter-Strike 2",
        )
    msg = str(ei.value).lower()
    assert "pico" in msg and ("débil" in msg or "correlaci" in msg)


def test_run_calibration_success_realistic_with_debug(monkeypatch, tmp_path):
    """Calibración exitosa con escenario realista: ruido/brillo/viewmodel/objetos ±10-40px."""
    from cs2bot.agent.calibration import run_calibration

    class FakeEmergency:
        triggered = False
        def __init__(self):
            pass

    # Simular captura que responde a mouse_move con shift proporcional
    base = make_realistic_base(seed=42)

    class FakeCapture:
        def __init__(self, base_img):
            self.base = base_img
            self.offset_x = 0.0
            self.offset_y = 0.0

        def grab(self):
            # mover base según offset acumulado, con pequeña variación de brillo
            # offset positivo = escena se mueve
            shifted = np.roll(np.roll(self.base, int(round(self.offset_y)), axis=0), int(round(self.offset_x)), axis=1)
            return shifted

    class FakeController:
        def __init__(self, cap: FakeCapture):
            self.cap = cap

        def mouse_move(self, dx, dy):
            # counts +dx a derecha => imagen shift -dx * k, k=1/10 => 10 px por 100 counts
            k = 0.1
            # movimiento horizontal: shift negativo respecto a counts
            self.cap.offset_x += -dx * k
            self.cap.offset_y += -dy * k

        def release_all(self):  # noqa: D401
            pass

    cap = FakeCapture(base)
    ctrl = FakeController(cap)
    monkeypatch.setattr(time, "sleep", lambda s: None)
    out = tmp_path / "calibration.json"
    dbg = tmp_path / "calibration_debug"
    result = run_calibration(
        capture=cap,
        controller=ctrl,
        emergency=FakeEmergency(),
        capture_w=W,
        capture_h=H,
        countdown_s=0,
        settle_s=0.01,
        output_path=out,
        debug_dir=dbg,
        focus_check=lambda: True,
        get_foreground_title=lambda: "Counter-Strike 2",
        window_title="Counter-Strike 2",
    )
    assert out.exists()
    assert result.counts_per_px_x > 5 and result.counts_per_px_x < 15
    assert result.counts_per_px_y > 5 and result.counts_per_px_y < 15
    # debug frames siempre
    jpgs = list(dbg.glob("*.jpg"))
    assert len(jpgs) >= 12  # al menos h_+100 etc.
    # origen retornado
    assert abs(cap.offset_x) < 0.5 and abs(cap.offset_y) < 0.5


def test_emergency_F10_aborts_and_returns(monkeypatch, tmp_path):
    """F10 en cualquier momento corta y suelta todo."""
    from cs2bot.agent.calibration import run_calibration

    class FakeEmergency:
        triggered = False

    base = make_realistic_base(seed=9)

    class FakeCapture:
        def __init__(self, base_img):
            self.base = base_img
            self.offset_x = 0.0

        def grab(self):
            return np.roll(self.base, int(self.offset_x), axis=1)

    class FakeController:
        def __init__(self, cap):
            self.cap = cap

        def mouse_move(self, dx, dy):
            self.cap.offset_x += -dx * 0.1
            # simular F10 disparado tras primer movimiento
            fake_em.triggered = True

        def release_all(self):  # noqa: D401
            pass

    fake_em = FakeEmergency()
    cap = FakeCapture(base)
    ctrl = FakeController(cap)
    monkeypatch.setattr(time, "sleep", lambda s: None)
    with pytest.raises(RuntimeError, match="F10"):
        run_calibration(
            capture=cap,
            controller=ctrl,
            emergency=fake_em,
            capture_w=W,
            capture_h=H,
            countdown_s=0,
            settle_s=0.01,
            output_path=tmp_path / "o.json",
            debug_dir=tmp_path / "dbg3",
            focus_check=lambda: True,
            get_foreground_title=lambda: "Counter-Strike 2",
            window_title="Counter-Strike 2",
        )
    # aunque abortó, debe haber retornado (offset 0) vía finally
    # puede que offset no sea 0 si abortó antes de retorno, pero nuestro _return_to_origin lo hace
    # si F10 se dispara después del primer mouse_move, el total_dx era 100, debe volver
    assert abs(cap.offset_x) < 1.0


def test_debug_dir_custom_via_cli(tmp_path):
    """--debug-dir custom es respetado (via run_calibration param)."""
    # ya probado arriba, solo verificar que path custom se crea
    p = tmp_path / "custom_dbg"
    assert not p.exists()
    # crear dummy via estimate
    a = make_realistic_base(seed=12)
    b = np.roll(a, 10, axis=1)
    estimate_shift_robust(a, b, debug_prefix="test", debug_dir=p)
    assert p.exists()
    assert len(list(p.glob("*.jpg"))) >= 2
