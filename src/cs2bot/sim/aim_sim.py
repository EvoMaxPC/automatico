"""BLOQUE D - simulación aim usando política real del agente con fakes."""
from __future__ import annotations

import random
import statistics
from pathlib import Path
from typing import List

from cs2bot.agent.aim import error_to_counts, aim_point
from cs2bot.agent.policy import Policy
from cs2bot.agent.tracker import Tracker
from cs2bot.vision.detector import Detection
from cs2bot.config import load_config

FIXED_WARNING = "Simulación aproximada: sirve para descartar valores malos, no para fijar los definitivos."


def _fake_state():
    from cs2bot.agent.state import AgentState

    return AgentState(alive=True, health=100, ammo_clip=30, ammo_reserve=90, weapon_name="weapon_ak47", round_phase="live", is_stale=False, has_gsi=True, received_at=0)


def simulate_one(
    aim_gain: float = 0.6,
    aim_settle_ms: int | None = None,
    seed: int = 0,
    steps: int = 30,
    err0_px: float = 100.0,
) -> dict:
    cfg = load_config()
    # override gain / settle
    agent_cfg = cfg.agent.model_copy(update={"aim_gain": aim_gain, **({"aim_settle_ms": aim_settle_ms} if aim_settle_ms is not None else {})})
    rng = random.Random(seed)
    # Tracker no necesario para sim, solo policy
    from cs2bot.agent.aim import deg_to_counts

    # simular blanco que se mueve poco
    err = err0_px
    policy = Policy(agent_cfg, cfg.keys, rng=rng, clock=lambda: 0)
    # crear detección inicial a err0 del crosshair
    cx, cy = agent_cfg.crosshair_xy
    det = Detection(cls=0, name="ct", conf=0.9, x1=cx + err - 10, y1=cy - 20, x2=cx + err + 10, y2=cy + 20)
    from cs2bot.agent.tracker import Track

    track = Track(id=1, det=det, hits=2, misses=0, confirmed=True, last_update_t=0)

    errs = []
    for s in range(steps):
        # mover detección según error actual (simulando que agente no se movió aún, blanco estático)
        # policy calcula mouse_dx
        det2 = Detection(cls=0, name="ct", conf=0.9, x1=cx + err - 10, y1=cy - 20, x2=cx + err + 10, y2=cy + 20)
        track.det = det2
        # inject velocity 0 para lead
        track.vel_x = 0
        track.vel_y = 0
        act = policy.update(_fake_state(), [track], [], track, frame_t=float(s) * 0.05, frame_seq=s, frame_repeated=False, det_age_frames=0, coasting=False, frame_hash=f"h{s}")
        # aplicar movimiento simulado: err se reduce según counts emitidos (aprox: dx_counts / counts_per_px)
        cpx = agent_cfg.counts_per_px_x or 4.0
        # aim_gain afecta policy internamente, pero además actuamos
        # para sim simple: err -= act.mouse_dx / cpx (con ruido)
        if act.mouse_dx != 0:
            err -= act.mouse_dx / max(cpx, 0.1)
        # pequeño drift blanco
        err += rng.uniform(-1, 1) * 0.5
        errs.append(round(err, 2))
        if abs(err) < agent_cfg.aim_deadzone_px:
            break
    ok = abs(err) <= 15
    return {"aim_gain": aim_gain, "final_err": round(err, 2), "converged": ok, "errs": errs, "steps": len(errs)}


def run_sweep(
    gains: List[float],
    seed: int = 0,
    output_dir: Path | None = None,
) -> Path:
    if output_dir is None:
        output_dir = Path("runs/sim")
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for g in gains:
        res = simulate_one(aim_gain=g, seed=seed)
        rows.append(res)

    md_path = output_dir / "sweep.md"
    lines: list[str] = []
    lines.append("| aim_gain | final_err | converge | steps |")
    lines.append("|---|---|---|---|")
    for r in rows:
        lines.append(f"| {r['aim_gain']} | {r['final_err']} | {'sí' if r['converged'] else 'no'} | {r['steps']} |")
    lines.append("")
    lines.append(FIXED_WARNING)
    lines.append("")
    final_errs = [r["final_err"] for r in rows]
    if final_errs:
        lines.append(f"mediana final_err: {statistics.median(final_errs):.1f}")
    lines.append(f"seed: {seed}")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(FIXED_WARNING)
    return md_path
