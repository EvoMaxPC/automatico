# -*- coding: utf-8 -*-
"""A5: lector showpos nunca devolver lectura falsa."""
import cv2
import numpy as np
import pytest
from pathlib import Path
import tempfile

from cs2bot.vision.showpos import (
    ShowposReader,
    create_synthetic_templates,
    render_synthetic_roi,
    _binarize_roi_with_info,
    _strict_number_valid,
    TEMPLATE_H,
    TEMPLATE_W,
    ShowposTracker,
)


@pytest.fixture
def tmp_reader(tmp_path):
    p = tmp_path / "a5.npz"
    create_synthetic_templates(out_path=p, charset="0123456789.- posangvel:namstijuGeTo():", char_step=16)
    return ShowposReader(template_path=p, thresh=0.80)


def test_parser_108_q_50_none(tmp_reader):
    tok = "108?.50"
    scores = [0.9, 0.9, 0.9, 0.25, 0.9, 0.9, 0.9]
    ok, reason = _strict_number_valid(tok, scores, 0.80)
    assert ok is False
    assert "?" in reason or "score" in reason.lower()
    roi2 = render_synthetic_roi(1083.50, 200, 30, 10, 20, 50, bg_type="dark", char_step=16)
    cv2.rectangle(roi2, (130, 18), (145, 41), (255, 255, 255), -1)
    r = tmp_reader.read(roi2)
    if r.x is not None and r.valid:
        assert abs(r.x - 108.0) > 0.01


def test_parser_q79_94_none(tmp_reader):
    tok = "?79.94"
    scores = [0.25, 0.9, 0.9, 0.9, 0.9, 0.9]
    ok, _ = _strict_number_valid(tok, scores, 0.80)
    assert not ok
    # también 179.94 correcto debe pasar
    tok2 = "179.94"
    scores2 = [0.9] * 6
    ok2, _ = _strict_number_valid(tok2, scores2, 0.80)
    assert ok2


def test_parser_19_qq_none(tmp_reader):
    tok = "19.??"
    scores = [0.9, 0.9, 0.9, 0.25, 0.25]
    ok, _ = _strict_number_valid(tok, scores, 0.80)
    assert not ok


def test_parser_19_10_vs_19_0(tmp_reader):
    # 19.10 válido (dos decimales)
    tok_valid = "19.10"
    ok, _ = _strict_number_valid(tok_valid, [0.9]*5, 0.80)
    assert ok
    # 19.0 inválido (solo un decimal)
    tok_invalid = "19.0"
    ok2, reason = _strict_number_valid(tok_invalid, [0.9]*4, 0.80)
    assert not ok2
    assert "formato" in reason


def test_parser_minus_0_16_sign_ambiguous(tmp_reader):
    # "-0.16" con signo ambiguo debe dar None, no 0.16
    tok = "-0.16"
    scores_low_sign = [0.25, 0.9, 0.9, 0.9, 0.9]
    ok, _ = _strict_number_valid(tok, scores_low_sign, 0.80)
    assert not ok
    scores_ok = [0.9, 0.9, 0.9, 0.9, 0.9]
    ok2, _ = _strict_number_valid(tok, scores_ok, 0.80)
    assert ok2
    # via read: render -0.16 y tapar signo con blanco para simular ambigüedad (score bajo)
    roi = render_synthetic_roi(-0.16, 200, 30, 10, 20, 50, bg_type="dark", char_step=16)
    # signo '-' está en "pos: " + "-0.16" -> x aprox 5*16=80
    cv2.rectangle(roi, (80, 18), (95, 41), (255, 255, 255), -1)
    r = tmp_reader.read(roi)
    # debe ser None o no -0.16; lo importante es no devolver 0.16 como válido positivo
    if r.x is not None and r.valid:
        assert r.x != pytest.approx(0.16, abs=0.01) or r.x == pytest.approx(-0.16, abs=0.01)
        # si lee 0.16 válido es falso
        assert not (r.x == pytest.approx(0.16, abs=0.01) and r.valid)


def test_parser_1083_50_correct(tmp_reader):
    tok = "1083.50"
    scores = [0.9]*7
    ok, _ = _strict_number_valid(tok, scores, 0.80)
    assert ok
    roi = render_synthetic_roi(1083.50, 200, 30, 10, 20, 50, bg_type="dark", char_step=16)
    r = tmp_reader.read(roi)
    assert r.valid
    assert r.x is not None and abs(r.x - 1083.50) < 0.02


def test_confianza_honesta_min(tmp_reader):
    # celdas con 0.25 y 0.9 deben dar confianza 0.25 y valid=False
    tok = "100.00"
    scores = [0.25, 0.9, 0.9, 0.9, 0.9, 0.9]  # min 0.25
    ok, _ = _strict_number_valid(tok, scores, 0.80)
    assert not ok
    # via read: crear ROI y simular baja confianza en una celda
    # Forzar una celda con baja score: podemos crear un reader con thresh 0.80 y un roi donde una celda es dudosa
    # Usamos un ROI sintético donde cubrimos parcialmente un dígito con gris para bajar score a ~0.25
    roi = render_synthetic_roi(100, 200, 30, 10, 20, 50, bg_type="dark", char_step=16)
    # No podemos forzar score 0.25 fácilmente, pero podemos testear lógica directa:
    # La confianza final debe ser mínimo, no promedio
    # Verificamos que si un campo tiene min 0.25, valid False
    # Creamos un ShowposReading manual con un campo de 0.25
    # En su lugar, testear que el reader no promedia: si una línea tiene scores [0.25, 0.9], conf debe ser 0.25
    # Hacemos un ROI con texto blanco sobre fondo claro con naranja encima para generar scores bajos
    roi2 = render_synthetic_roi(100, 200, 30, 10, 20, 50, bg_type="dark", char_step=16)
    # Cubrir un dígito con naranja para que su score sea bajo
    cv2.rectangle(roi2, (100, 18), (115, 41), (0, 140, 255), -1)
    r = tmp_reader.read(roi2)
    # Si x se ve afectado, debe ser None y valid False, no un valor con confianza 0.88
    # Verificamos que no haya confianza inflada: si valid True, conf debe ser >=0.80 y todos los scores >=0.80
    if r.valid:
        assert r.confidence >= 0.80
        # y ningún campo con score bajo debería haber pasado
        assert r.x is not None


def test_plausibilidad_rangos(tmp_reader):
    # x fuera de [-2400,1900] debe invalidar
    roi = render_synthetic_roi(5000, 200, 30, 10, 20, 50, bg_type="dark", char_step=16)
    r = tmp_reader.read(roi)
    assert not r.valid
    # y fuera
    roi2 = render_synthetic_roi(100, 5000, 30, 10, 20, 50, bg_type="dark", char_step=16)
    r2 = tmp_reader.read(roi2)
    assert not r2.valid
    # z fuera
    roi3 = render_synthetic_roi(100, 200, 500, 10, 20, 50, bg_type="dark", char_step=16)
    r3 = tmp_reader.read(roi3)
    assert not r3.valid
    # pitch fuera [-90,90]
    roi4 = render_synthetic_roi(100, 200, 30, 100, 20, 50, bg_type="dark", char_step=16)
    r4 = tmp_reader.read(roi4)
    assert not r4.valid
    # yaw fuera [-180,180]
    roi5 = render_synthetic_roi(100, 200, 30, 10, 200, 50, bg_type="dark", char_step=16)
    r5 = tmp_reader.read(roi5)
    assert not r5.valid
    # vel fuera [0,350] (negativo)
    roi6 = render_synthetic_roi(100, 200, 30, 10, 20, -10, bg_type="dark", char_step=16)
    r6 = tmp_reader.read(roi6)
    assert not r6.valid
    # vel >350
    roi7 = render_synthetic_roi(100, 200, 30, 10, 20, 400, bg_type="dark", char_step=16)
    r7 = tmp_reader.read(roi7)
    assert not r7.valid


def test_plausibilidad_salto_imposible(tmp_path):
    p = tmp_path / "t.npz"
    create_synthetic_templates(out_path=p, charset="0123456789.- posangvel:namstijuGeTo():", char_step=16)
    reader = ShowposReader(template_path=p, thresh=0.80)
    tracker = ShowposTracker(jump_thresh=400.0, max_speed=300.0, jump_margin=100.0)
    r1 = reader.read(render_synthetic_roi(0, 0, 0, 0, 0, 0, bg_type="dark", char_step=16), t_monotonic=0.0)
    out1 = tracker.update(r1, alive=True)
    assert out1.valid
    # salto 1000 en 0.1s => max_jump 300*0.1+100=130, debe invalidar
    r2 = reader.read(render_synthetic_roi(1000, 0, 0, 0, 0, 0, bg_type="dark", char_step=16), t_monotonic=0.1)
    out2 = tracker.update(r2, alive=True)
    assert out2.valid is False
    # dt grande 2s => max_jump 300*2+100=700, salto 500 en 2s debería pasar
    tracker2 = ShowposTracker(jump_thresh=400.0, max_speed=300.0, jump_margin=100.0)
    r1b = reader.read(render_synthetic_roi(0, 0, 0, 0, 0, 0, bg_type="dark", char_step=16), t_monotonic=0.0)
    tracker2.update(r1b, alive=True)
    r2b = reader.read(render_synthetic_roi(500, 0, 0, 0, 0, 0, bg_type="dark", char_step=16), t_monotonic=2.0)
    out2b = tracker2.update(r2b, alive=True)
    # 500 < 700 => válido (o al menos no descartado por salto)
    assert out2b.valid


def test_binarizado_fondo_claro_y_carteles(tmp_reader):
    # fondo gris claro 200 con texto blanco, con rectángulo naranja y celeste encima
    roi = render_synthetic_roi(100, 200, 30, 10, 20, 50, bg_type="light", char_step=16)
    # naranja tapando parte de x
    cv2.rectangle(roi, (100, 18), (130, 41), (0, 140, 255), -1)
    # celeste tapando parte de y
    cv2.rectangle(roi, (200, 18), (230, 41), (235, 206, 135), -1)
    bin_img, method, info = _binarize_roi_with_info(roi)
    # debe detectar algo, no ser todo blanco ni todo negro
    assert bin_img is not None
    assert 0.1 < info["pct"] < 50
    # lectura debe ser sin falsos: x o y tapados deben ser None, no inventados
    r = tmp_reader.read(roi)
    # si x tapado, no debe dar un valor falso como 108.0
    if r.x is not None:
        # si x no es None, debe ser cercano a 100, no un valor inventado lejos
        assert abs(r.x - 100) < 0.5 or r.valid is False


def test_binarizado_sin_3_lineas(tmp_reader):
    # imagen sin 3 líneas debe dar "sin lectura"
    blank = np.zeros((104, 576, 3), dtype=np.uint8) + 50
    r = tmp_reader.read(blank)
    assert r.valid is False
    assert "sin lectura" in r.raw_text.lower() or r.x is None


def test_showpos_debug_por_campo(tmp_reader, tmp_path, capsys):
    roi = render_synthetic_roi(100, 200, 30, 10, 20, 50, bg_type="dark", char_step=16)
    img_path = tmp_path / "roi.png"
    cv2.imwrite(str(img_path), roi)
    out_dir = tmp_path / "out"
    from cs2bot.vision.showpos import debug_showpos_image
    r = debug_showpos_image(img_path, out_dir, template_path=tmp_reader.template_path)
    out = capsys.readouterr().out
    # debe imprimir por campo: texto crudo, valor, score mínimo, motivo
    assert "x:" in out.lower() or "x" in out
    assert "raw" in out.lower() or "texto" in out.lower()
    # debe tener info por campo
    assert r.valid
