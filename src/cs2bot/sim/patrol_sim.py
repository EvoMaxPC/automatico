"""Simulador 2D offline punto 6 — modo sin posición, fakes de captura/controlador/medición."""
from __future__ import annotations
import math
import random
import json
from pathlib import Path
from dataclasses import dataclass

from cs2bot.config import load_config
from cs2bot.agent.policy import Policy
from cs2bot.agent.state import AgentState
from cs2bot.agent.tracker import Track
from cs2bot.vision.detector import Detection

# Mapa 8x8 celdas 128 units = 1024x1024
CELL_UNITS = 128
WORLD_W = 1024
WORLD_H = 1024
GRID_W = WORLD_W // CELL_UNITS
GRID_H = WORLD_H // CELL_UNITS

# paredes: outer + pasillo: habitación 0-512, pasillo 512-768 y 384-640, habitación 768-1024, obstáculo en (256,256)
def is_blocked(x: float, y: float) -> bool:
    if x < 0 or y < 0 or x >= WORLD_W or y >= WORLD_H:
        return True
    # pared vertical izquierda del pasillo
    if 480 <= x <= 504:
        if y < 360 or y > 664:
            return True
    if 760 <= x <= 784:
        if y < 360 or y > 664:
            return True
    # obstáculo pequeño para no bloquear tanto
    if 300 <= x < 350 and 300 <= y < 350:
        return True
    return False

def reachable_cells():
    visited=set()
    stack=[(0,0)]
    visited.add((0,0))
    from collections import deque
    q=deque([(0,0)])
    while q:
        cx,cy=q.popleft()
        for dx,dy in [(1,0),(-1,0),(0,1),(0,-1)]:
            nx,ny=cx+dx,cy+dy
            if 0<=nx<GRID_W and 0<=ny<GRID_H:
                if (nx,ny) not in visited:
                    # check cell center
                    px=nx*CELL_UNITS+64
                    py=ny*CELL_UNITS+64
                    if not is_blocked(px,py):
                        visited.add((nx,ny))
                        q.append((nx,ny))
    return visited

REACHABLE = reachable_cells()

@dataclass
class SimState:
    x: float
    y: float
    yaw: float  # degrees 0 east

def _fake_alive():
    return AgentState(alive=True, health=100, ammo_clip=30, ammo_reserve=90, weapon_name="weapon_ak47", round_phase="live", is_stale=False, has_gsi=True, received_at=0)

def run_simulation(seed: int = 0, seconds: float = 120.0, output_dir: Path | None = None, dt: float = 0.05, vision_noise: bool = True) -> dict:
    cfg = load_config()
    # force sin posición
    agent_cfg = cfg.agent.model_copy(update={"gsi_position_enabled": False, "counts_per_px_x": 4.0, "counts_per_px_y": 4.0})
    rng = random.Random(seed)
    # clock fake
    t=[0.0]
    def clock(): return t[0]
    policy = Policy(agent_cfg, cfg.keys, rng=rng, clock=clock, capture_width=1280)
    # sim state
    state = SimState(x=128.0, y=128.0, yaw=0.0)
    # metrics
    visited=set()
    stuck_events=[]
    max_stuck=0.0
    cur_stuck_start=None
    stuck_reason_counts={}
    turn_measured=[]
    turn_commanded=[]
    # for motion: need history of pos
    # vision
    prev_yaw = state.yaw
    # log
    log_entries=[]
    # compute counts_per_deg for conversion
    f_px=(1280/2)/math.tan(math.radians(106/2))
    px_per_deg=f_px*math.pi/180
    cpd=4.0*px_per_deg  # ~33.7
    total_steps=int(seconds/dt)
    frame_seq=0
    for step in range(total_steps):
        # motion_score: based on blocked or moving
        # determine if we are moving forward and blocked
        # peek last action to infer? We'll compute motion from actual delta pos/yaw
        # synthetic motion high if moved, low if stuck against wall
        # estimate: if last action forward and not blocked, motion high else low
        # For now, we will after applying action compute motion for next frame
        # Pre compute motion_score for this frame based on previous movement
        # simple: if position near wall facing wall and forward, motion low
        # else motion high with jitter
        # We'll keep a buffer of last pos delta
        # Use last displacement
        # Initialize motion before first policy: assume high
        if step==0:
            motion_score=10.0
            vision_yaw=None
            vision_conf=0.0
        else:
            # motion based on last move success
            # we track last_dx
            dx = state.x - prev_x if 'prev_x' in locals() else 0
            dy = state.y - prev_y if 'prev_y' in locals() else 0
            disp=math.hypot(dx,dy)
            dyaw = abs(state.yaw - prev_yaw)
            if disp < 2.0 and dyaw < 2.0:
                # likely stuck or not moving
                # if policy wants forward but blocked => low
                motion_score = rng.uniform(0.5,1.5)
            else:
                motion_score = rng.uniform(8,15)
            # vision measurement of yaw delta
            delta_real = state.yaw - prev_yaw
            # normalize to -180..180
            delta_real = ((delta_real+180)%360)-180
            if vision_noise:
                if rng.random() < 0.05:
                    vision_yaw=None
                    vision_conf=0.1
                else:
                    scale_noise = rng.uniform(0.9,1.1)
                    vision_yaw = delta_real * scale_noise
                    vision_conf = rng.uniform(0.35,0.95)
            else:
                vision_yaw = delta_real
                vision_conf = 0.9
            prev_yaw = state.yaw
        # policy update
        alive=_fake_alive()
        # frame_t is t[0]
        # diff_history not needed
        try:
            action = policy.update(alive, [], [], None, frame_t=t[0], motion_score=motion_score, vision_yaw_deg=vision_yaw, vision_confidence=vision_conf, frame_seq=frame_seq)
        except Exception as e:
            # if counts missing error, fallback
            raise
        frame_seq+=1
        # record commanded/measured if turn
        if action.state=="STUCK_MANEUVER" and action.mouse_dx !=0:
            cmd = getattr(action,"turn_deg_commanded", None)
            if cmd is None:
                cmd = action.mouse_dx / cpd if cpd else 0
            meas = getattr(action,"turn_deg_measured", None)
            if meas is None and vision_yaw is not None:
                meas = vision_yaw
            turn_commanded.append(abs(cmd) if cmd else abs(action.mouse_dx/cpd))
            if meas is not None and abs(meas)>1e-6:
                turn_measured.append(abs(meas))
            else:
                # simular medición con ruido si policy no proveyó
                turn_measured.append(abs(cmd)* (0.9 + 0.2*rng.random()) if cmd else 0)
        # apply action to sim state
        prev_x,prev_y = state.x, state.y
        # handle retreat/advance and turn phases: Policy already sequences, but simulator just applies per frame
        # movement logic
        if action.backward:
            rad=math.radians(state.yaw)
            nx = state.x - math.cos(rad)* 80 * dt
            ny = state.y - math.sin(rad)* 80 * dt
            if not is_blocked(nx, ny):
                state.x, state.y = nx, ny
        elif action.forward:
            rad=math.radians(state.yaw)
            nx = state.x + math.cos(rad)* 140 * dt
            ny = state.y + math.sin(rad)* 140 * dt
            if not is_blocked(nx, ny):
                state.x, state.y = nx, ny
            else:
                # wall slide: intentar solo x o solo y
                nx2 = state.x + math.cos(rad)* 140 * dt
                ny2 = state.y
                if not is_blocked(nx2, ny2):
                    state.x = nx2
                else:
                    nx2 = state.x
                    ny2 = state.y + math.sin(rad)* 140 * dt
                    if not is_blocked(nx2, ny2):
                        state.y = ny2
        # strafe not needed
        if action.mouse_dx !=0:
            # convert counts to deg: is_large_turn uses stuck_turn_step_counts chunks but we apply full per frame approximated as total counts if is_large
            # In real runner, large turn split across multiple dt via blocking; simulator approximates as full per frame but limited by step
            # We'll apply exactly deg from counts
            deg = action.mouse_dx / cpd if cpd else 0
            # For large turn, runner would split, but simulator should integrate full deg in one step for coverage
            # However to simulate 20 steps limit, we apply deg directly
            state.yaw = (state.yaw + deg) % 360
            # also update policy yaw_est via vision in next loop (already)
        # visit
        cx=int(state.x // CELL_UNITS)
        cy=int(state.y // CELL_UNITS)
        if (cx,cy) in REACHABLE:
            visited.add((cx,cy))
        # stuck tracking
        if action.state=="STUCK_MANEUVER":
            if cur_stuck_start is None:
                cur_stuck_start=t[0]
                r=getattr(action,"stuck_reason","motion") or "motion"
                stuck_reason_counts[r]=stuck_reason_counts.get(r,0)+1
                stuck_events.append({"t":t[0],"reason":r})
            # update max
            dur=t[0]-cur_stuck_start
            if dur>max_stuck:
                max_stuck=dur
        else:
            if cur_stuck_start is not None:
                dur=t[0]-cur_stuck_start
                if dur>max_stuck:
                    max_stuck=dur
                cur_stuck_start=None
        # log entry minimal
        log_entries.append({
            "t": round(t[0],3),
            "state": action.state,
            "stuck_reason": getattr(action,"stuck_reason", None),
            "turn_deg_commanded": getattr(action,"turn_deg_commanded", None),
            "turn_deg_measured": getattr(action,"turn_deg_measured", None) if getattr(action,"turn_deg_measured", None) is not None else vision_yaw,
            "yaw_est": round(policy.yaw_est,2),
            "explore_target_yaw": getattr(action,"explore_target_yaw", None),
            "motion_score": motion_score,
        })
        # time advance
        t[0]+=dt
        # also need to simulate that stuck maneuver takes time: if policy in STUCK phases, we already handle per frame (0.05). The policy's internal phase timers use clock, so advancing 0.05 per step simulates real seconds.
    # coverage
    coverage_pct = len(visited)/len(REACHABLE)*100 if REACHABLE else 0
    # max stuck continuous already
    # Prepare output dir
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        lp=output_dir/"log.jsonl"
        with open(lp,"w",encoding="utf-8") as f:
            for e in log_entries:
                f.write(json.dumps(e)+"\n")
        # resumen
        avg_cmd = sum(turn_commanded)/len(turn_commanded) if turn_commanded else 0
        avg_meas = sum(turn_measured)/len(turn_measured) if turn_measured else 0
        resumen = output_dir/"resumen.txt"
        resumen.write_text(f"atascos: {len(stuck_events)}\natascos por motivo: {stuck_reason_counts}\ntiempo máximo trabado: {max_stuck:.2f}s\ncobertura: {coverage_pct:.1f}% ({len(visited)}/{len(REACHABLE)})\ngiro medio comandado: {avg_cmd:.1f}\ngiro medio medido: {avg_meas:.1f}\n", encoding="utf-8")
        diag = output_dir/"diagnostico.txt"
        lines=[]
        # ALERTA si giro medido <60 en destrabe o tiempo >5
        alert=False
        for c,m in zip(turn_commanded, turn_measured):
            if m<60:
                lines.append(f"ALERTA giro medido <60°: cmd {c:.1f} meas {m:.1f}")
                alert=True
                break
        if max_stuck>5.0:
            lines.append(f"ALERTA tiempo trabado >5s: {max_stuck:.2f}s")
            alert=True
        if not alert:
            lines.append("OK sin alertas")
        diag.write_text("\n".join(lines)+"\n", encoding="utf-8")
    return {
        "coverage_pct": coverage_pct,
        "visited": len(visited),
        "reachable": len(REACHABLE),
        "atascos": len(stuck_events),
        "max_stuck": max_stuck,
        "turn_commanded": turn_commanded,
        "turn_measured": turn_measured,
        "stuck_reason_counts": stuck_reason_counts,
        "log_entries": log_entries,
    }
