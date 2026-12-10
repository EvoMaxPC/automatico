# -*- coding: utf-8 -*-
"""Loader de fixtures reales showpos (PNG + TXT).

Formato TXT (ASCII):
  pos:  -346.17 472.15 59.15
  ang:  #### 89.80 0.00
  vel:  0.00 (0.00)
Cada linea etiqueta ':' + dos espacios + contenido.
'#' marca celda tapada -> valor None, no se usa para plantillas.

Parser tokens izquierda->derecha: numeros (-?\d+(?:\.\d+)?) o bloques #+.
  pos: x,y,z
  ang: pitch,yaw,roll
  vel: vel (primer numero)
Se salta si no hay PNG.
"""
from __future__ import annotations
import re
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

FIXTURES_DIR = Path(__file__).parent / "fixtures" / "showpos_real"

TOKEN_RE = re.compile(r"-?\d+(?:\.\d+)?|#+")

@dataclass
class FixtureExpected:
    x: Optional[float]
    y: Optional[float]
    z: Optional[float]
    pitch: Optional[float]
    yaw: Optional[float]
    roll: Optional[float]
    vel: Optional[float]
    raw_lines: list[str]

def _parse_tokens(tokens: list[str]) -> list[Optional[float]]:
    out: list[Optional[float]] = []
    for tok in tokens:
        if set(tok) == {"#"}:
            out.append(None)
        else:
            try:
                out.append(float(tok))
            except Exception:
                out.append(None)
    return out

def parse_fixture_txt(txt_path: Path | str) -> FixtureExpected:
    p = Path(txt_path)
    text = p.read_text(encoding="utf-8")
    lines = [l.rstrip("\n") for l in text.splitlines() if l.strip() != ""]
    # keep raw for debug
    x = y = z = pitch = yaw = roll = vel = None
    for line in lines:
        if ":" not in line:
            continue
        label, rest = line.split(":", 1)
        label = label.strip().lower()
        # tokens in order
        tokens = TOKEN_RE.findall(rest)
        vals = _parse_tokens(tokens)
        if label == "pos":
            if len(vals) >= 1:
                x = vals[0]
            if len(vals) >= 2:
                y = vals[1]
            if len(vals) >= 3:
                z = vals[2]
        elif label == "ang":
            if len(vals) >= 1:
                pitch = vals[0]
            if len(vals) >= 2:
                yaw = vals[1]
            if len(vals) >= 3:
                roll = vals[2]
        elif label == "vel":
            if len(vals) >= 1:
                vel = vals[0]
    return FixtureExpected(x=x, y=y, z=z, pitch=pitch, yaw=yaw, roll=roll, vel=vel, raw_lines=lines)

def list_fixtures(dir_path: Path | str | None = None) -> list[tuple[Path, Path, FixtureExpected]]:
    base = Path(dir_path) if dir_path else FIXTURES_DIR
    if not base.exists():
        return []
    pngs = sorted(base.glob("*.png"))
    out = []
    for png in pngs:
        txt = png.with_suffix(".txt")
        if not txt.exists():
            continue
        exp = parse_fixture_txt(txt)
        out.append((png, txt, exp))
    return out

def has_real_fixtures(dir_path: Path | str | None = None) -> bool:
    return len(list_fixtures(dir_path)) > 0

def skip_if_no_fixtures():
    import pytest
    if not has_real_fixtures():
        pytest.skip(f"sin fixtures reales en {FIXTURES_DIR} (esperado real_01.png/.txt sin commit)")
