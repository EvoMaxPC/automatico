"""Tests Block B: calibración correlación de fase."""

import json
import numpy as np

from cs2bot.agent.calibration import phase_correlation, compute_counts_per_px, get_stable_region


def make_textured_image(w=128, h=128):
    # gradiente + ruido
    y, x = np.mgrid[0:h, 0:w]
    img = (x * 2 + y * 1 + np.random.randint(0, 50, size=(h, w))).astype(np.uint8)
    return img


def shift_image(img, dx, dy):
    # desplaza con wrap o con ceros? Usar roll para correlación cíclica
    return np.roll(np.roll(img, dy, axis=0), dx, axis=1)


def test_phase_correlation_positive_shift():
    img = make_textured_image()
    dx, dy = 10, -5
    shifted = shift_image(img, dx, dy)
    # phase_correlation devuelve desplazamiento de shifted respecto a img?
    # Nuestra implementación FA*conj(FB) debería dar +dx si b está desplazada +dx
    # Probamos ambas direcciones
    est_dx, est_dy, peak = phase_correlation(img, shifted)
    # peak fuerte
    assert peak > 0.3
    assert est_dx == dx
    assert est_dy == dy


def test_phase_correlation_negative_shift():
    img = make_textured_image()
    dx, dy = -15, 7
    shifted = shift_image(img, dx, dy)
    est_dx, est_dy, peak = phase_correlation(img, shifted)
    assert peak > 0.3
    assert est_dx == dx
    assert est_dy == dy


def test_phase_correlation_weak_peak():
    # imagen uniforme negra -> pico débil
    a = np.zeros((64, 64), dtype=np.uint8)
    b = np.zeros((64, 64), dtype=np.uint8)
    _, _, peak = phase_correlation(a, b)
    assert peak < 0.2


def test_get_stable_region():
    frame = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)
    region = get_stable_region(frame, 1280, 720)
    # debe ser 0.25-0.75 en x => 0.5*1280=640 ancho, 0.1-0.5 en y =>0.4*720=288 alto
    assert region.shape[0] == int(720 * 0.4)
    assert region.shape[1] == int(1280 * 0.5)


def test_compute_counts_per_px():
    # muestras counts 100 -> shift 10 => ratio 10, counts 200 -> shift 20 =>10, 400->40=>10
    samples = [(100, 10), (200, 20), (400, 40), (-100, -10), (-200, -20)]
    median, disp, _ = compute_counts_per_px(samples)
    assert abs(median - 10.0) < 0.01
    assert disp < 0.01
    # dispersión 25%
    samples2 = [(100, 10), (200, 10)]  # ratios 10 y 20 => disp (20-10)/15=0.66
    median2, disp2, _ = compute_counts_per_px(samples2)
    assert disp2 > 0.25


def test_calibration_with_fake_capture_controller(tmp_path, monkeypatch):
    """Test run_calibration con captura y controller falsos."""
    from cs2bot.agent.calibration import run_calibration
    import time

    # Mock emergency
    class FakeEmergency:
        triggered = False

    # Crear imagen base con textura
    base = make_textured_image(640, 360)  # small
    # Para simular desplazamiento, usaremos captura que responde a mouse_move
    # Necesitamos simular que mover +D counts desplaza imagen -D/0.1 px (counts_per_px 0.1 => 10 px por 100 counts)
    # Simplificado: si counts_per_px real es 0.1, shift = -counts * 0.1 inverso? 
    # Nuestra estimate usa shift medido, ratio = |counts|/|shift| => 0.1 => shift 10 por 100
    # Simularemos que el sistema real produce shift = -counts * k donde k = 1/10 =0.1? Actually ratio = counts/|shift| => shift = counts/ratio
    # Si ratio 10, shift = count/10
    # Entonces para counts 100, shift 10

    # Implementaremos FakeCapture que mantiene offset acumulado
    class FakeCapture:
        def __init__(self, base_img):
            self.base = base_img
            self.offset_x = 0
            self.offset_y = 0
            self.w = base_img.shape[1]
            self.h = base_img.shape[0]

        def grab(self):
            # devolver imagen desplazada según offset
            # offset positivo en captura significa que el escenario se movió
            # Para simplificar, usaremos roll con offset acumulado * k
            # Pero necesitamos BGR 3 canales para main
            img = shift_image(self.base, int(self.offset_x), int(self.offset_y))
            # expandir a BGR
            bgr = np.stack([img, img, img], axis=2)
            return bgr

    class FakeController:
        def __init__(self, capture):
            self.cap = capture
            self.events = []

        def mouse_move(self, dx, dy):
            # mover offset: mouse +dx a derecha => imagen shift -dx * k
            # elegimos k=0.1 para simular counts_per_px 10
            # shift = -dx / 10
            # Pero para simplificar, shift = -dx //10 ?? Usamos ratio 10
            # Para counts 100, shift -10
            k = 1 / 10.0
            self.cap.offset_x += -dx * k
            self.cap.offset_y += -dy * k
            self.events.append((dx, dy))

        def release_all(self):
            pass

    base_img = make_textured_image(200, 120)
    cap = FakeCapture(base_img)
    ctrl = FakeController(cap)
    # monkeypatch time.sleep to no-op for speed
    monkeypatch.setattr(time, "sleep", lambda s: None)

    # run calibration con pocas muestras: modificaremos mags dentro de run_calibration? Es hardcodeado
    # Pero podemos llamar compute directamente
    # En su lugar, probamos que run_calibration completo funciona con nuestros fakes y no falla por pico débil
    # Nuestra base tiene textura, pico fuerte, debería pasar
    # Sobrescribimos sleep ya
    out_path = tmp_path / "calibration.json"
    result = run_calibration(
        capture=cap,
        controller=ctrl,
        emergency=FakeEmergency(),
        capture_w=1280,
        capture_h=720,
        countdown_s=0,
        settle_s=0.01,
        output_path=out_path,
        focus_check=lambda: True,
        get_foreground_title=lambda: "Counter-Strike 2",
        window_title="Counter-Strike 2",
    )
    assert out_path.exists()
    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert "counts_per_px_x" in data
    assert abs(data["counts_per_px_x"] - 10.0) < 1.0  # aprox 10
    assert data["capture_width"] == 1280
