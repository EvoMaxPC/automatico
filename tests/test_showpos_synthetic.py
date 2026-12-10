# -*- coding: utf-8 -*-
"""Tests sintéticos showpos: 200 casos ≥95%, fondos variados, occlusión pitch, corrupta, parsing, etc."""

import random
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from cs2bot.vision.showpos import (
    ShowposReader,
    create_synthetic_templates,
    render_synthetic_roi,
    _binarize_roi,
    _find_text_lines,
    estimate_char_step,
    ShowposTracker,
    TEMPLATE_H,
    TEMPLATE_W,
)


@pytest.fixture
def tmp_templates(tmp_path):
    p = tmp_path / "showpos_glyphs.npz"
    create_synthetic_templates(out_path=p, font_scale=1.0, thickness=1)
    return p


def test_synthetic_200_cases_ge95(tmp_templates):
    reader = ShowposReader(template_path=tmp_templates)
    random.seed(0)
    ok = 0
    total = 200
    for i in range(total):
        x = random.uniform(-2000, 2000)
        y = random.uniform(-2000, 2000)
        z = random.uniform(0, 100)
        pitch = random.uniform(-89, 89)
        yaw = random.uniform(-180, 180)
        vel = random.uniform(0, 400)
        bg = random.choice(["dark", "light", "noisy"])
        roi = render_synthetic_roi(x, y, z, pitch, yaw, vel, bg_type=bg, char_step=16)
        r = reader.read(roi)
        if r.valid and r.x is not None and abs(r.x - x) < 0.02 and r.y is not None and abs(r.y - y) < 0.02 and r.z is not None and abs(r.z - z) < 0.02 and r.pitch is not None and abs(r.pitch - pitch) < 0.02 and r.yaw is not None and abs(r.yaw - yaw) < 0.02 and r.vel is not None and abs(r.vel - vel) < 0.02:
            ok += 1
    assert ok / total >= 0.95, f"solo {ok}/{total} {ok/total*100:.1f}%"


def test_cartel_occlusion_pitch_valid_yaw(tmp_templates):
    reader = ShowposReader(template_path=tmp_templates)
    roi = render_synthetic_roi(100, 200, 50, 10.5, 45.0, 100, bg_type="dark", char_step=16)
    # tapar pitch: cubrir área de pitch en segunda línea (primeros 6 chars tras label)
    # segunda línea y ~58-81, x_cut 80, pitch ocupa 0-5*16=80px dentro de línea recortada
    roi[58:82, 80:80+6*16] = 80
    r = reader.read(roi)
    # pitch puede ser None pero yaw debe leerse y valid True (x,y,z,yaw presentes)
    assert r.valid is True or r.yaw is not None
    # si pitch tapado, pitch es None pero yaw sigue
    if r.pitch is None:
        assert r.yaw is not None and abs(r.yaw - 45.0) < 0.5
    else:
        assert abs(r.yaw - 45.0) < 0.5


def test_corrupta_valid_false(tmp_templates):
    reader = ShowposReader(template_path=tmp_templates)
    # imagen sin texto
    blank = np.zeros((151, 672, 3), dtype=np.uint8)
    r = reader.read(blank)
    assert r.valid is False
    # imagen corrupta ruido
    noisy = np.random.randint(0, 255, (151, 672, 3), dtype=np.uint8)
    r2 = reader.read(noisy)
    assert r2.valid is False


def test_parsing_negativos_grandes(tmp_templates):
    reader = ShowposReader(template_path=tmp_templates)
    roi = render_synthetic_roi(-1999.99, -1700.0, 9999.99, -89.99, 179.99, 0.0, bg_type="dark", char_step=16)
    r = reader.read(roi)
    assert r.valid
    assert abs(r.x - (-1999.99)) < 0.02
    assert abs(r.y - (-1700.0)) < 0.02
    assert abs(r.z - 9999.99) < 0.02
    assert abs(r.pitch - (-89.99)) < 0.02
    assert abs(r.yaw - 179.99) < 0.02


def test_showpos_tracker_salto_descartado(tmp_templates):
    # salto 1000 >400 debe descartar y valid False en tracker
    tracker = ShowposTracker(jump_thresh=400.0)
    # primera lectura ok
    r1 = ShowposReader(template_path=tmp_templates).read(render_synthetic_roi(0, 0, 0, 0, 0, 0, bg_type="dark", char_step=16))
    out1 = tracker.update(r1, alive=True)
    assert out1.valid
    # segunda lectura con salto 1000
    r2 = ShowposReader(template_path=tmp_templates).read(render_synthetic_roi(1000, 0, 0, 0, 0, 0, bg_type="dark", char_step=16))
    out2 = tracker.update(r2, alive=True)
    # debe considerar inválida por salto (valid False o mantener anterior)
    assert out2.valid is False or out2.x == 0


def test_showpos_tracker_respawn_aceptado(tmp_templates):
    tracker = ShowposTracker(jump_thresh=400.0)
    r1 = ShowposReader(template_path=tmp_templates).read(render_synthetic_roi(0, 0, 0, 0, 0, 0, bg_type="dark", char_step=16))
    tracker.update(r1, alive=True)
    # muerte
    tracker.update(r1, alive=False)
    # respawn con salto grande debe aceptarse
    r2 = ShowposReader(template_path=tmp_templates).read(render_synthetic_roi(1000, 1000, 50, 0, 90, 0, bg_type="dark", char_step=16))
    out2 = tracker.update(r2, alive=True)
    assert out2.valid and abs(out2.x - 1000) < 0.5


def test_yaw_wrap(tmp_templates):
    tracker = ShowposTracker(jump_thresh=400.0)
    r1 = ShowposReader(template_path=tmp_templates).read(render_synthetic_roi(0, 0, 0, 0, 179.0, 0, bg_type="dark", char_step=16))
    tracker.update(r1, alive=True)
    r2 = ShowposReader(template_path=tmp_templates).read(render_synthetic_roi(1, 0, 0, 0, -179.0, 0, bg_type="dark", char_step=16))
    out2 = tracker.update(r2, alive=True)
    # salto yaw 358 no es salto pos, tracker no debe descartar por yaw wrap
    assert out2.valid


def test_estimate_char_step():
    # bin sintético debe dar 16
    p = Path(tempfile.mktemp(suffix=".npz"))
    create_synthetic_templates(out_path=p)
    roi = render_synthetic_roi(0, 0, 0, 0, 0, 0, bg_type="dark", char_step=16)
    bin_img = _binarize_roi(roi)
    step = estimate_char_step(bin_img)
    assert 14 <= step <= 18


def test_templates_utf8(tmp_templates):
    import numpy as np
    data = np.load(str(tmp_templates), allow_pickle=True)
    chars = list(data["chars"])
    assert " " in chars
    assert "-" in chars
    assert "." in chars
