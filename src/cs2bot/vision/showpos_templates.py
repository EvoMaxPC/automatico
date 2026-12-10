# -*- coding: utf-8 -*-
"""Generador de plantillas supervisadas desde fixtures PNG+TXT."""
from __future__ import annotations
from pathlib import Path
import typer
import cv2
import numpy as np

from .showpos import (
    _binarize_roi_with_info,
    _find_text_lines_with_info,
    estimate_char_step_float,
    _normalize_glyph,
    TEMPLATE_H,
    TEMPLATE_W,
    CHARSET,
)

def run_from_fixtures(dir_path: Path, out_path: Path, yes: bool, font: Path | None, size: int):
    import typer as _typer
    base = Path(dir_path)
    if not base.exists():
        _typer.secho(f"Directorio {base} no existe", fg=typer.colors.RED, err=True)
        raise typer.Exit(1)
    pngs = sorted(base.glob("*.png"))
    if not pngs:
        if font is None:
            _typer.secho(f"Sin PNG en {base}. Usa --font <ttf> como fallback o agrega fixtures.", fg=typer.colors.RED, err=True)
            raise typer.Exit(1)
        else:
            pngs = []
    if pngs:
        missing = []
        for png in pngs:
            txt = png.with_suffix(".txt")
            if not txt.exists():
                missing.append(str(png))
        if missing:
            _typer.secho(f"Falta TXT para PNG: {missing}", fg=typer.colors.RED, err=True)
            raise typer.Exit(1)
        outp = Path(out_path)
        if outp.exists() and not yes:
            if not _typer.confirm(f"{outp} existe, sobrescribir?", default=False):
                _typer.echo("Cancelado")
                raise typer.Exit(0)
        variants: dict[str, list[np.ndarray]] = {}
        char_step_vals: list[float] = []
        for png in pngs:
            txt = png.with_suffix(".txt")
            img = cv2.imread(str(png))
            if img is None:
                _typer.secho(f"No se pudo leer {png}", fg=typer.colors.RED, err=True)
                raise typer.Exit(1)
            bin_img, meth, info = _binarize_roi_with_info(img)
            lines, linfo = _find_text_lines_with_info(bin_img)
            eligible = []
            for y0, y1 in lines:
                alto = y1 - y0
                if alto < TEMPLATE_H * 0.6:
                    continue
                eligible.append((y0, y1))
            txt_lines = [l.rstrip("\n") for l in txt.read_text(encoding="utf-8").splitlines() if l.strip() != ""]
            N = len(txt_lines)
            M = len(eligible)
            if M < N:
                _typer.secho(f"{png.name}: detectadas {M} lineas {eligible} < txt {N} {txt_lines}", fg=typer.colors.RED, err=True)
                _typer.echo(f"Lineas detectadas: {lines} (thr={linfo.get('thr',0):.1f})")
                raise typer.Exit(1)
            if M > N + 1:
                _typer.secho(f"{png.name}: detectadas {M} lineas {eligible} > txt {N}+1 (sobran >1). Revisa ROI/name cortada.", fg=typer.colors.RED, err=True)
                _typer.echo(f"Lineas: {eligible} txt: {txt_lines}")
                raise typer.Exit(1)
            sel = eligible[-N:] if N else []
            x0_candidates = []
            for y0, y1 in sel:
                row = bin_img[y0:y1, :]
                col_sum = np.sum(row > 127, axis=0)
                nz = np.where(col_sum > 0)[0]
                if len(nz):
                    x0_candidates.append(int(nz[0]))
            if not x0_candidates:
                _typer.secho(f"{png.name}: no se hallo x0 (sin blancos)", fg=typer.colors.RED, err=True)
                raise typer.Exit(1)
            x0 = min(x0_candidates)
            step_f, _ = estimate_char_step_float(bin_img)
            char_step_vals.append(float(step_f))
            for idx_line, (y0, y1) in enumerate(sel):
                txt_line = txt_lines[idx_line]
                for k, ch in enumerate(txt_line):
                    if ch == "#":
                        continue
                    x_start = int(round(x0 + k * step_f))
                    x_end = int(round(x0 + (k + 1) * step_f))
                    if x_end > bin_img.shape[1]:
                        x_end = bin_img.shape[1]
                    if x_start >= x_end or x_start >= bin_img.shape[1]:
                        continue
                    cell = bin_img[y0:y1, x_start:x_end]
                    if cell.size == 0:
                        continue
                    norm = _normalize_glyph(cell, TEMPLATE_H, TEMPLATE_W)
                    if ch not in variants:
                        variants[ch] = []
                    if len(variants[ch]) < 3:
                        variants[ch].append(norm)
            _typer.echo(f"{png.name}: {N} lineas -> step {step_f:.2f} x0 {x0} meth {meth} pct {info.get('pct',0):.2f}%")
        avg_step = float(np.mean(char_step_vals)) if char_step_vals else 17.0
        _typer.echo("\nTabla caracter -> muestras:")
        for ch in sorted(variants.keys(), key=lambda c: ord(c)):
            disp = ch if ch.strip() != "" else " (espacio)"
            _typer.echo(f"  '{disp}' : {len(variants[ch])}")
        missing = [c for c in CHARSET if c not in variants and c != " "]
        for c in "():":
            if c not in variants and c not in missing:
                missing.append(c)
        if missing:
            _typer.echo(f"Faltan del charset ({len(missing)}): {missing}")
        else:
            _typer.echo("Charset completo")
        chars_arr = []
        tpls_arr = []
        for ch, glyphs in variants.items():
            for g in glyphs:
                chars_arr.append(ch)
                tpls_arr.append(g)
        if " " not in variants:
            chars_arr.append(" ")
            tpls_arr.append(np.zeros((TEMPLATE_H, TEMPLATE_W), dtype=np.uint8))
        chars_np = np.array(chars_arr, dtype=object)
        tpls_np = np.stack(tpls_arr, axis=0)
        outp.parent.mkdir(parents=True, exist_ok=True)
        np.savez(str(outp), chars=chars_np, templates=tpls_np, char_w=TEMPLATE_W, char_h=TEMPLATE_H, char_step=round(avg_step), source=f"fixtures {len(pngs)} dir {base} step {avg_step:.2f}")
        _typer.echo(f"Guardado {outp} {len(chars_arr)} glifos ({len(variants)} caracteres) char_step={avg_step:.2f} ({round(avg_step)})")
        _typer.echo("\nAUTOEVALUACION (datos de entrenamiento), no mide generalizacion")
        from cs2bot.vision.showpos import ShowposReader as _Reader
        from tests.showpos_fixtures import parse_fixture_txt as _parse
        reader = _Reader(template_path=outp)
        for png in pngs:
            txt = png.with_suffix(".txt")
            exp = _parse(txt)
            img = cv2.imread(str(png))
            r = reader.read(img)
            def fmt(v):
                return "None" if v is None else f"{v:.2f}"
            _typer.echo(f"{png.name}: esperado pos ({fmt(exp.x)},{fmt(exp.y)},{fmt(exp.z)}) pitch {fmt(exp.pitch)} yaw {fmt(exp.yaw)} vel {fmt(exp.vel)}")
            _typer.echo(f"  leido   pos ({fmt(r.x)},{fmt(r.y)},{fmt(r.z)}) pitch {fmt(r.pitch)} yaw {fmt(r.yaw)} vel {fmt(r.vel)} valid {r.valid} conf {r.confidence:.2f}")
            # exactitud por celda
            # celdas totales sin # y ok si numeros coinciden
            # simplificado: si pos/yaw/vel coinciden dentro 0.02
            ok = 0
            tot = 0
            # pos
            for a,b in [(exp.x,r.x),(exp.y,r.y),(exp.z,r.z),(exp.yaw,r.yaw),(exp.vel,r.vel)]:
                if a is not None and b is not None:
                    tot+=1
                    if abs(a-b)<0.02:
                        ok+=1
                elif a is None and b is None:
                    tot+=1
                    ok+=1
                elif a is None and b is None:
                    pass
            # pitch
            if exp.pitch is None or r.pitch is None:
                tot+=1
                if exp.pitch is None and r.pitch is None:
                    ok+=1
            else:
                tot+=1
                if abs(exp.pitch - r.pitch)<0.02:
                    ok+=1
            _typer.echo(f"  celdas pos/yaw/vel/pitch: {ok}/{tot} exactas")
        _typer.echo(f"Fixtures {len(pngs)} evaluados con reader nuevo")
        return
    # fallback font
    if font is not None:
        fpath = Path(font)
        if not fpath.exists():
            _typer.secho(f"Fuente {fpath} no existe", fg=typer.colors.RED, err=True)
            raise typer.Exit(1)
        try:
            from PIL import Image, ImageDraw, ImageFont
        except Exception as e:
            _typer.secho(f"Pillow no instalado para fallback font: {e}", fg=typer.colors.RED, err=True)
            raise typer.Exit(1)
        outp = Path(out_path)
        if outp.exists() and not yes:
            if not _typer.confirm(f"{outp} existe, sobrescribir?", default=False):
                _typer.echo("Cancelado")
                raise typer.Exit(0)
        chars = list(CHARSET)
        tpls = []
        for ch in chars:
            if ch == " ":
                tpls.append(np.zeros((TEMPLATE_H, TEMPLATE_W), dtype=np.uint8))
                continue
            img = Image.new("L", (TEMPLATE_W*3, TEMPLATE_H*3), 0)
            draw = ImageDraw.Draw(img)
            try:
                fnt = ImageFont.truetype(str(fpath), size)
            except Exception:
                fnt = ImageFont.load_default()
            draw.text((TEMPLATE_W, TEMPLATE_H), ch, fill=255, font=fnt, anchor="mm")
            arr = np.array(img, dtype=np.uint8)
            cy, cx = arr.shape[0]//2, arr.shape[1]//2
            crop = arr[cy-TEMPLATE_H//2:cy+TEMPLATE_H//2, cx-TEMPLATE_W//2:cx+TEMPLATE_W//2]
            _, bin_crop = cv2.threshold(crop, 127, 255, cv2.THRESH_BINARY)
            norm = _normalize_glyph(bin_crop, TEMPLATE_H, TEMPLATE_W)
            tpls.append(norm)
        chars_np = np.array(chars, dtype=object)
        tpls_np = np.stack(tpls, axis=0)
        outp.parent.mkdir(parents=True, exist_ok=True)
        np.savez(str(outp), chars=chars_np, templates=tpls_np, char_w=TEMPLATE_W, char_h=TEMPLATE_H, char_step=17, source=f"font {fpath} size {size}")
        _typer.echo(f"Guardado {outp} desde fuente {fpath} {len(chars)} glifos")
        return
    _typer.secho("Usa --from-fixtures --dir <dir> o --font <ttf>", fg=typer.colors.RED, err=True)
    raise typer.Exit(1)
