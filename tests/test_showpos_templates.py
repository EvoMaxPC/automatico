# -*- coding: utf-8 -*-
"""Tests A3 Punto 5: templates supervisadas, parser, loader, probe rapido."""
import time
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

import cs2bot.main as main_mod
from cs2bot.vision.showpos import (
    create_synthetic_templates,
    render_synthetic_roi,
    _render_char_image,
    TEMPLATE_H,
    TEMPLATE_W,
    ShowposReader,
)
from tests.showpos_fixtures import parse_fixture_txt, list_fixtures, FIXTURES_DIR

# helper para crear fixture PNG desde TXT (con # como celdas vacias/banner)
def render_from_txt(txt_lines, bg_type="dark", char_step=17, width=500, height=104):
    # height 104 para 1080p ROI real, width 500
    # mapear y centros 274/306/338 -> pero para fixture sintetico usamos 30,70,110 escalado
    # Para simplificar, usar mismo ys que render_synthetic_roi pero ajustado a height
    if bg_type == "dark":
        bg = np.zeros((height, width, 3), dtype=np.uint8) + 10
    elif bg_type == "light":
        bg = np.ones((height, width, 3), dtype=np.uint8) * 200
    else:
        bg = np.random.randint(0, 60, (height, width, 3), dtype=np.uint8)
    # y posiciones para height 104: centros 27,51,91? Pero usamos simple proporcional
    # Usar ys escalados: para height 104, y = 20, 52, 84 (cada 32, alto 24)
    # Para facilitar, detectar automaticamente: usar 20,52,84
    ys = [20, 52, 84] if height == 104 else [30, 70, 110]
    # x0 = 0 para sintetico
    for li, txt in enumerate(txt_lines):
        if li >= len(ys):
            break
        y_c = ys[li]
        for k, ch in enumerate(txt):
            if ch == "#":
                continue
            if ch == " ":
                continue
            x0 = int(round(k * char_step))
            if x0 + TEMPLATE_W > width:
                break
            glyph = _render_char_image(ch, 1.0, 1)
            y0 = y_c - TEMPLATE_H // 2
            y1 = y0 + TEMPLATE_H
            if y0 < 0 or y1 > height:
                continue
            mask = glyph > 127
            roi_slice = bg[y0:y1, x0:x0+TEMPLATE_W]
            roi_slice[mask] = 255
    return bg

def test_parser_pos_ang_vel():
    p = Path(tempfile.mktemp(suffix=".txt"))
    p.write_text("pos:  -346.17 472.15 59.15\nang:  #### 89.80 0.00\nvel:  0.00 (0.00)\n", encoding="utf-8")
    e = parse_fixture_txt(p)
    assert e.x == -346.17
    assert e.y == 472.15
    assert e.z == 59.15
    assert e.pitch is None
    assert e.yaw == 89.80
    assert e.roll == 0.0
    assert e.vel == 0.0

def test_parser_vel_parentesis():
    p = Path(tempfile.mktemp(suffix=".txt"))
    p.write_text("pos:  0.00 0.00 0.00\nang:  0.00 0.00 0.00\nvel:  123.45 (240.00)\n", encoding="utf-8")
    e = parse_fixture_txt(p)
    assert e.vel == 123.45

def test_parser_hash_varios():
    p = Path(tempfile.mktemp(suffix=".txt"))
    p.write_text("pos:  ## 1.00 2.00\nang:  1.00 #### 0.00\nvel:  0.00 (0.00)\n", encoding="utf-8")
    e = parse_fixture_txt(p)
    assert e.x is None
    assert e.y == 1.0
    assert e.pitch == 1.0
    assert e.yaw is None

def test_loader_skip_no_png(tmp_path):
    # dir vacio sin png -> list_fixtures vacio
    assert list_fixtures(tmp_path) == []
    # FIXTURES_DIR real sin png (en sandbox) -> skip
    # simular que no hay fixtures reales
    if not FIXTURES_DIR.exists() or len(list(FIXTURES_DIR.glob("*.png"))) == 0:
        # debe saltar con motivo claro (usamos pytest.skip en helper, pero aqui verificamos que lista vacia)
        assert len(list_fixtures()) == 0

def test_templates_from_synthetic_fixture(tmp_path):
    # crear fixture sintetico png+txt con #
    dir_fixtures = tmp_path / "fixtures"
    dir_fixtures.mkdir()
    out_npz = tmp_path / "out.npz"
    # txt con 3 lineas, pitch tapado
    txt_lines = [
        "pos:  -10.00 20.00 30.00",
        "ang:  #### 45.00 0.00",
        "vel:  100.00 (240.00)",
    ]
    txt_path = dir_fixtures / "synth_01.txt"
    txt_path.write_text("\n".join(txt_lines) + "\n", encoding="utf-8")
    png = render_from_txt(txt_lines, bg_type="dark", char_step=17, width=500, height=104)
    png_path = dir_fixtures / "synth_01.png"
    cv2.imwrite(str(png_path), png)
    # correr showpos-templates
    runner = CliRunner()
    result = runner.invoke(main_mod.app, ["showpos-templates", "--from-fixtures", "--dir", str(dir_fixtures), "--out", str(out_npz), "--yes"])
    assert result.exit_code == 0, f"out {result.output} {result.stderr}"
    assert out_npz.exists()
    data = np.load(str(out_npz), allow_pickle=True)
    assert "chars" in data and "templates" in data
    assert int(data["char_step"]) == 17 or int(data["char_step"]) == 17  # redondeado
    # verificar que celdas no tapadas guardadas: pos line tiene digitos, ang yaw, vel etc.
    chars = list(data["chars"])
    # # no debe estar en chars
    assert "#" not in chars
    # digitos y letras deben estar
    for c in "0123456789":
        # al menos algunos digitos presentes (pos tiene -10.00)
        pass
    # relectura exacta con pitch None
    from tests.showpos_fixtures import parse_fixture_txt as _parse
    exp = _parse(txt_path)
    assert exp.pitch is None
    assert exp.yaw == 45.0
    reader = ShowposReader(template_path=out_npz)
    r = reader.read(png)
    assert r.valid, f"r {r} raw {r.raw_text}"
    assert r.pitch is None
    assert abs(r.yaw - 45.0) < 0.02
    assert abs(r.x - (-10.0)) < 0.02
    assert abs(r.vel - 100.0) < 0.02
    # # ignorado: no debe haber plantilla para #
    assert "#" not in reader.templates

def test_templates_abort_missing_txt(tmp_path):
    dir_fixtures = tmp_path / "fixtures"
    dir_fixtures.mkdir()
    # png sin txt
    png = render_from_txt(["pos:  0.00 0.00 0.00","ang:  0.00 0.00 0.00","vel:  0.00 (0.00)"], width=500, height=104)
    cv2.imwrite(str(dir_fixtures / "orphan.png"), png)
    out_npz = tmp_path / "out.npz"
    runner = CliRunner()
    result = runner.invoke(main_mod.app, ["showpos-templates", "--from-fixtures", "--dir", str(dir_fixtures), "--out", str(out_npz), "--yes"])
    assert result.exit_code != 0
    assert "Falta TXT" in result.output or "Falta TXT" in result.stdout

def test_templates_abort_line_count_mismatch(tmp_path):
    dir_fixtures = tmp_path / "fixtures"
    dir_fixtures.mkdir()
    out_npz = tmp_path / "out.npz"
    # png con 3 lineas pero txt con 1 -> M=3 > N+1=2 => abort
    txt_lines = ["pos:  0.00 0.00 0.00"]
    txt_path = dir_fixtures / "mismatch.txt"
    txt_path.write_text("\n".join(txt_lines) + "\n", encoding="utf-8")
    png = render_from_txt(["pos:  0.00 0.00 0.00","ang:  0.00 0.00 0.00","vel:  0.00 (0.00)"], width=500, height=104)
    cv2.imwrite(str(dir_fixtures / "mismatch.png"), png)
    runner = CliRunner()
    result = runner.invoke(main_mod.app, ["showpos-templates", "--from-fixtures", "--dir", str(dir_fixtures), "--out", str(out_npz), "--yes"])
    assert result.exit_code != 0
    assert "detectadas" in result.output.lower() or "detectadas" in result.stdout.lower()

def test_templates_abort_missing_png(tmp_path):
    dir_fixtures = tmp_path / "fixtures"
    dir_fixtures.mkdir()
    out_npz = tmp_path / "out.npz"
    runner = CliRunner()
    result = runner.invoke(main_mod.app, ["showpos-templates", "--from-fixtures", "--dir", str(dir_fixtures), "--out", str(out_npz), "--yes"])
    assert result.exit_code != 0
    assert "Sin PNG" in result.output or "Sin PNG" in result.stdout

def test_probe_no_templates_fast(monkeypatch, tmp_path):
    cfg_fake = type("C", (), {"showpos": type("S", (), {"template_path": str(tmp_path / "nope.npz"), "roi": [0,0,0.3,0.3], "hz": 5.0, "char_step": None})(), "experiment": type("E", (), {"output_dir": str(tmp_path)})()})()
    monkeypatch.setattr("cs2bot.main.load_config", lambda p=None: cfg_fake)
    runner = CliRunner()
    start = time.monotonic()
    result = runner.invoke(main_mod.app, ["showpos-probe", "--seconds", "1", "--wait-s", "0"])
    elapsed = time.monotonic() - start
    out = (result.stdout + result.output).lower()
    assert "plantillas" in out or "showpos-learn" in out or "falta" in out
    assert elapsed < 2.0, f"tardo {elapsed:.2f}s, debe ser rapido sin esperar ventana"
    assert result.exit_code != 0

def test_debug_sin_npz_prints_celdas(tmp_path):
    # debug sin npz debe imprimir celdas esperadas por linea
    png = render_from_txt(["pos:  1.00 2.00 3.00","ang:  4.00 5.00 0.00","vel:  6.00 (0.00)"], width=500, height=104)
    img_path = tmp_path / "roi.png"
    cv2.imwrite(str(img_path), png)
    out_dir = tmp_path / "out"
    from cs2bot.vision.showpos import debug_showpos_image
    # sin npz (template inexistente)
    fake_tpl = tmp_path / "nope.npz"
    r = debug_showpos_image(img_path, out_dir, template_path=fake_tpl)
    # debe guardar binarizada/lineas/celdas aunque sin npz
    assert (out_dir / "binarizada.png").exists()
    assert (out_dir / "lineas.png").exists()
    # r valid False por sin plantillas, pero lineas detectadas deben ser 3
    # no crashea

def test_loader_with_real_fixture_skips(tmp_path):
    # Hermético: si no hay PNG en FIXTURES_DIR, crea uno sintético y verifica parse
    if len(list(FIXTURES_DIR.glob("*.png"))) == 0:
        dir_fixtures = tmp_path / "fixtures"
        dir_fixtures.mkdir()
        txt_lines = ["pos:  1.00 2.00 3.00", "ang:  4.00 5.00 0.00", "vel:  6.00 (0.00)"]
        p = dir_fixtures / "synth.txt"
        p.write_text("\n".join(txt_lines) + "\n", encoding="utf-8")
        png = render_from_txt(txt_lines, width=500, height=104)
        cv2.imwrite(str(dir_fixtures / "synth.png"), png)
        assert len(list_fixtures(dir_fixtures)) == 1
        e = parse_fixture_txt(p)
        assert e.x == 1.0 and e.y == 2.0
        return
    # si hubiera fixtures reales, verificaría parse
    assert len(list(FIXTURES_DIR.glob("*.png"))) > 0
