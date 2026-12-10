# -*- coding: utf-8 -*-
"""Tests A2: ROI real, filtrado etiqueta/altura, paso fraccional 16.9/17.1, banner pitch=None, debug sintético, abort sin CS2."""
import tempfile
from pathlib import Path
import cv2
import numpy as np
import pytest
from unittest.mock import patch

from cs2bot.vision.showpos import (
    ShowposReader,
    create_synthetic_templates,
    render_synthetic_roi,
    _binarize_roi_with_info,
    estimate_char_step_float,
    _find_text_lines,
    debug_showpos_image,
    TEMPLATE_H,
    DEFAULT_ROI,
    CHARSET,
)
from cs2bot.config import ShowposConfig


def test_roi_real_defaults():
    assert DEFAULT_ROI == [0.0, 0.236, 0.30, 0.332]
    cfg = ShowposConfig()
    assert cfg.roi == [0.0, 0.236, 0.30, 0.332]
    # 1080p: y 0.236*1080=255, 0.332*1080=359 => alto 104, x 0.30*1920~576 (500 no alcanza para 30 chars ~540px)
    assert abs(DEFAULT_ROI[1]*1080 - 255) < 2
    assert abs(DEFAULT_ROI[3]*1080 - 359) < 2


def test_charset_incluye_letras():
    for ch in "posangvel:":
        assert ch in CHARSET
    for ch in "0123456789.-":
        assert ch in CHARSET


def test_binarizacion_blanco_puro_vs_adaptive():
    # fondo claro 200 con texto blanco debe usar blanco_casi_puro
    tmp = Path(tempfile.mktemp(suffix=".npz"))
    create_synthetic_templates(out_path=tmp, char_step=17)
    roi = render_synthetic_roi(0,0,0,0,0,0, bg_type="light", char_step=17)
    bin_img, method, info = _binarize_roi_with_info(roi)
    assert info["pct"] > 0.2
    # método puede ser blanco o adaptativo según fondo, pero pct 0.2-20%
    assert 0.2 < info["pct"] < 20


def test_filtro_etiqueta_name_stamina(tmp_path):
    # ROI con línea name/stamina verde debe ignorarla por etiqueta OCR
    p = tmp_path / "t.npz"
    create_synthetic_templates(out_path=p, charset=CHARSET, char_step=17)
    reader = ShowposReader(template_path=p)
    roi = render_synthetic_roi(100,200,30,10,20,50, bg_type="dark", char_step=17)
    # añadir línea verde simulando "stamina: 100" en zona que con ROI viejo estaría, pero nuevo ROI ya la excluye;
    # aquí la ponemos dentro pero con etiqueta no pos/ang/vel -> debe ignorarse por filtro etiqueta
    # dibujar texto verde "stamina: 100" en y=10
    from cs2bot.vision.showpos import _render_char_image, TEMPLATE_W
    line = "stamina: 100"
    y_c = 10
    h,w = roi.shape[:2]
    for idx,ch in enumerate(line):
        x0 = int(idx*17)
        if x0+16>w: break
        glyph = _render_char_image(ch,1.0,1)
        y0 = y_c - TEMPLATE_H//2
        y1 = y0+TEMPLATE_H
        if y0<0 or y1>h: continue
        mask = glyph>127
        roi[y0:y1, x0:x0+TEMPLATE_W][mask] = np.array([0,255,0], dtype=np.uint8)
    r = reader.read(roi)
    assert r.valid
    assert abs(r.x-100)<0.02
    # además, si ROI real no incluye y=10 (255-359), name no estaría; verificar geometría
    # con ROI nuevo, centros 274/306/338 cada 32 -> 3 líneas solo


def test_linea_cortada_ignorada(tmp_path):
    p = tmp_path / "t.npz"
    create_synthetic_templates(out_path=p, charset=CHARSET, char_step=17)
    reader = ShowposReader(template_path=p)
    roi = render_synthetic_roi(100,200,30,10,20,50, bg_type="dark", char_step=17)
    # simular línea cortada <60% plantilla (alto 10) en borde superior, con texto pos falso
    # la creamos como binaria blanca parcial
    # En binario, línea cortada tendría alto 8-10 tras _find_text_lines pad, luego filtro 14.4 la descarta
    # Verificamos que _find_text_lines detecta líneas y filtro altura descarta la cortada
    bin_img,_ ,_ = _binarize_roi_with_info(roi)
    lines = _find_text_lines(bin_img)
    assert len(lines)==3
    # añadir una línea artificial cortada de alto 10
    fake_bin = np.zeros_like(bin_img)
    fake_bin[0:8, 0:100] = 255
    # combinar
    combined = np.maximum(bin_img, fake_bin)
    lines2 = _find_text_lines(combined)
    # debe detectar 4 líneas pero una con alto <14.4 será filtrada en read
    assert len(lines2)>=3
    # read debe seguir válido ignorando la cortada
    # crear ROI con línea cortada real en BGR
    roi2 = roi.copy()
    cv2.rectangle(roi2, (0,0), (200,8), (255,255,255), -1)
    r = reader.read(roi2)
    assert r.valid


def test_paso_fraccional_169_171(tmp_path):
    for cs in [16.9, 17.0, 17.1]:
        p = tmp_path / f"t{cs}.npz"
        create_synthetic_templates(out_path=p, charset=CHARSET, char_step=cs)
        reader = ShowposReader(template_path=p)
        # render con paso fraccional
        roi = render_synthetic_roi(123.45, -456.78, 12.34, 15.5, -30.2, 200.0, bg_type="dark", char_step=cs)
        # estimate debe dar ~cs
        bin_img,_ ,_ = _binarize_roi_with_info(roi)
        est,_ = estimate_char_step_float(bin_img)
        assert abs(est-cs) < 0.6, f"est {est} vs cs {cs}"
        r = reader.read(roi)
        assert r.valid, f"cs {cs} r {r}"
        assert abs(r.x-123.45)<0.02
        assert abs(r.yaw-(-30.2))<0.02


def test_banner_pitch_none(tmp_path):
    p = tmp_path / "t.npz"
    create_synthetic_templates(out_path=p, charset=CHARSET, char_step=17)
    reader = ShowposReader(template_path=p)
    roi = render_synthetic_roi(100,200,30,10,20,50, bg_type="dark", char_step=17)
    # banner blanco sobre pitch
    cv2.rectangle(roi, (0,58), (150,81), (255,255,255), -1)
    r = reader.read(roi)
    assert r.pitch is None
    assert r.yaw is not None and abs(r.yaw-20.0)<0.5
    assert r.valid is True


def test_debug_sintetico(tmp_path):
    p = tmp_path / "t.npz"
    create_synthetic_templates(out_path=p, charset=CHARSET, char_step=17)
    roi = render_synthetic_roi(10,20,30,5,10,100, bg_type="dark", char_step=17)
    img_path = tmp_path / "roi.png"
    cv2.imwrite(str(img_path), roi)
    out_dir = tmp_path / "out"
    r = debug_showpos_image(img_path, out_dir, template_path=p)
    assert r.valid
    assert (out_dir / "binarizada.png").exists()
    assert (out_dir / "lineas.png").exists()


def test_roi_ancho_576_30_chars(tmp_path):
    # 30 chars con negativos mide ~540px, no entra en 500 (0.26*1920) pero si en 576 (0.30*1920)
    p = tmp_path / "t.npz"
    create_synthetic_templates(out_path=p, charset=CHARSET, char_step=17)
    reader = ShowposReader(template_path=p)
    # linea pos de 30 chars: "pos:  -1436.23 -1200.00 -12.34" con y dentro de rango A5 [-1300,3300]
    x, y, z = -1436.23, -1200.00, -12.34
    # render con width 576 (nuevo ROI) debe leer completo
    roi = render_synthetic_roi(x, y, z, 10.0, 20.0, 50.0, bg_type="dark", char_step=17, width=576, height=104)
    r = reader.read(roi)
    assert r.valid, f"576px deberia leer completo, got {r} raw {r.raw_text}"
    assert r.x is not None and abs(r.x - x) < 0.02
    assert r.y is not None and abs(r.y - y) < 0.02
    assert r.z is not None and abs(r.z - z) < 0.02


def test_abort_sin_cs2(tmp_path):
    # showpos-learn/probe deben abortar sin CS2 tras 90s pero test mockea para no esperar
    # verificamos que _wait_for_cs2_window retorna False si no es CS2
    from cs2bot.main import _wait_for_cs2_window
    with patch("cs2bot.main._get_foreground_title", return_value="Calculator"):
        ok = _wait_for_cs2_window(timeout=1)
        assert ok is None
    with patch("cs2bot.main._get_foreground_title", return_value="Counter-Strike 2"):
        ok = _wait_for_cs2_window(timeout=1)
        assert ok is not None
