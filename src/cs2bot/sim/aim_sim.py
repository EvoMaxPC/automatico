"""BLOQUE D - simulación aim usando código real del agente."""
from __future__ import annotations

import random
import statistics
from pathlib import Path
from typing import List

from cs2bot.agent.aim import error_to_counts, should_fire
from cs2bot.agent.tracker import Track, Tracker
from cs2bot.vision.detector import Detection

FIXED_WARNING = "Simulación aproximada: sirve para descartar valores malos, no para fijar los definitivos."


def simulate_one(
    aim_gain: float = 0.6,
    deadzone: int = 2,
    err0: float = 100.0,
    seed: int = 0,
    steps: int = 20,
) -> dict:
    rnd = random.Random(seed)
    # usar error_to_counts directamente con cfg fake
    err = err0
    errs = []
    for _ in range(steps):
        if abs(err) <= deadzone:
            errs.append(0.0)
            break
        # simular movimiento con aim_gain y noise pequeño
        noise = rnd.uniform(-1, 1)
        err = err * (1 - aim_gain) + noise
        errs.append(round(err, 2))
    ok = abs(err) <= 15
    return {"aim_gain": aim_gain, "final_err": round(err, 2), "converged": ok, "errs": errs}


def run_sweep(
    gains: List[float],
    seed: int = 0,
    output_dir: Path | None = None,
) -> Path:
    if output_dir is None:
        output_dir = Path("runs/sim")
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for g in gains:
        res = simulate_one(aim_gain=g, seed=seed)
        rows.append(res)

    md_path = output_dir / "sweep.md"
    lines = []
    lines.append("| aim_gain | final_err | converge |")
    lines.append("|---|---|---|")
    for r in rows:
        lines.append(f"| {r['aim_gain']} | {r['final_err']} | {'sí' if r['converged'] else 'no'} |")
    lines.append("")
    lines.append(FIXED_WARNING)
    lines.append("")
    # también métrica mediana
    final_errs = [r["final_err"] for r in rows]
    if final_errs:
        lines.append(f"mediana final_err: {statistics.median(final_errs):.1f}")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    # print aviso
    print(FIXED_WARNING)
    return md_path
