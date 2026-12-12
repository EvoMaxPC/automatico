"""Métricas por episodio y resumen."""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Any


def extract_gsi_stats(gs) -> dict[str, Any]:
    """Extrae kills/deaths/assists/damage desde GameState.

    Campos existentes en modelo real: player.match_stats {kills, deaths, assists},
    player.state.round_totaldmg (daño por ronda), y map.round para verificar ronda.
    Si no existen, devuelve None y se documenta no inventar.
    Retorna también round y received_at para validación de recencia/daño.
    """
    if gs is None:
        return {"kills": None, "deaths": None, "assists": None, "damage": None, "round": None, "received_at": None}
    try:
        ms = {}
        if getattr(gs, "player", None) is not None:
            ms = getattr(gs.player, "match_stats", {}) or {}
        kills = ms.get("kills") if isinstance(ms, dict) else None
        deaths = ms.get("deaths") if isinstance(ms, dict) else None
        assists = ms.get("assists") if isinstance(ms, dict) else None
        damage = None
        if getattr(gs, "player", None) is not None and getattr(gs.player, "state", None) is not None:
            st = gs.player.state
            for attr in ("round_totaldmg", "damage", "total_damage", "round_damage"):
                if hasattr(st, attr):
                    v = getattr(st, attr)
                    if v is not None:
                        damage = v
                        break
                if isinstance(st, dict) and attr in st:
                    damage = st[attr]
                    break
        # round: map.round (verificar nombre real en gsi/models.py)
        rnd = None
        try:
            if getattr(gs, "map", None) is not None:
                rnd = getattr(gs.map, "round", None)
        except Exception:
            rnd = None
        recv = getattr(gs, "received_at", None)
        def norm(v):
            if v is None:
                return None
            try:
                return int(v)
            except Exception:
                try:
                    return float(v)
                except Exception:
                    return None
        return {"kills": norm(kills), "deaths": norm(deaths), "assists": norm(assists), "damage": norm(damage), "round": rnd, "received_at": recv}
    except Exception:
        return {"kills": None, "deaths": None, "assists": None, "damage": None, "round": None, "received_at": None}


def get_recent_snapshot(gsi_server, max_age_s: float = 3.0, wait_s: float = 3.0, poll_interval: float = 0.1) -> dict[str, Any] | None:
    """Obtiene snapshot GSI reciente (<max_age_s). Si no hay, espera hasta wait_s.

    Usa time.time() para comparar con received_at (que es time.time()).
    Si gsi_server es None o no hay dato reciente, retorna dict con todos None.
    """
    import time
    deadline = time.time() + wait_s
    while True:
        gs = None
        try:
            gs = gsi_server.latest() if gsi_server else None
        except Exception:
            gs = None
        if gs is not None:
            try:
                recv = getattr(gs, "received_at", None)
                if recv is not None:
                    age = time.time() - float(recv)
                    if age < max_age_s:
                        return extract_gsi_stats(gs)
                else:
                    # si no tiene timestamp, asumir reciente si existe
                    return extract_gsi_stats(gs)
            except Exception:
                pass
        if time.time() >= deadline:
            break
        time.sleep(poll_interval)
    # si no hay reciente, devolver todo None
    return {"kills": None, "deaths": None, "assists": None, "damage": None, "round": None, "received_at": None}


def delta_stats(start: dict, end: dict) -> tuple[dict[str, Any], bool]:
    """Delta robusto: si final<inicial => null y stats_reset=true. Nunca negativos.

    Retorna (delta_dict, stats_reset).
    damage: solo si round igual en ambos; si no, null.
    """
    out = {}
    reset = False
    # primero verificar si algún campo tiene reset
    for k in ("kills", "deaths", "assists"):
        s = start.get(k)
        e = end.get(k)
        if s is None or e is None:
            out[k] = None
        else:
            try:
                if int(e) < int(s):
                    out[k] = None
                    reset = True
                else:
                    out[k] = int(e) - int(s)
            except Exception:
                out[k] = None
    # damage: necesita round igual
    s_damage = start.get("damage")
    e_damage = end.get("damage")
    s_round = start.get("round")
    e_round = end.get("round")
    # si modelo no tiene round field (ambos None y no definido), dejar damage null siempre
    # Detectamos si MapInfo tiene round: si ambos son None por ausencia, igualmente null
    # Para ser estrictos: si s_round is None o e_round is None -> no podemos verificar, entonces damage null
    # Pero si el modelo no define round, extract siempre retornará None, entonces damage siempre null (correcto)
    if s_damage is None or e_damage is None:
        out["damage"] = None
    else:
        # verificar ronda
        if s_round is None or e_round is None:
            # sin ronda no podemos validar -> dejar null por seguridad (documentado)
            # Pero si el modelo sí tiene ronda y solo falta en este snapshot, también null
            out["damage"] = None
        elif s_round != e_round:
            out["damage"] = None
        else:
            try:
                if int(e_damage) < int(s_damage):
                    out["damage"] = None
                    reset = True
                else:
                    out["damage"] = int(e_damage) - int(s_damage)
            except Exception:
                out["damage"] = None
    return out, reset


def median_and_pct_engage(log_path: Path) -> tuple[Any, Any, Any]:
    """Lee log.jsonl y calcula mediana |err_x| en ENGAGE, pct <15, mediana latency e2e.

    Retorna (median_err, pct_under15, median_latency) con None si no hay datos.
    """
    if not log_path.exists():
        return None, None, None
    errs = []
    latencies = []
    engage_total = 0
    engage_under = 0
    try:
        for line in log_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except Exception:
                continue
            # latency
            lat = entry.get("latency_e2e_ms")
            if lat is not None:
                try:
                    latencies.append(float(lat))
                except Exception:
                    pass
            if entry.get("state") == "ENGAGE":
                err_x = entry.get("err_x")
                if err_x is not None:
                    try:
                        ax = abs(float(err_x))
                        errs.append(ax)
                        engage_total += 1
                        if ax < 15:
                            engage_under += 1
                    except Exception:
                        pass
                else:
                    # ENGAGE sin err_x no cuenta
                    pass
    except Exception:
        return None, None, None
    median_err = None
    pct = None
    if errs:
        try:
            median_err = float(statistics.median(errs))
        except Exception:
            median_err = None
        try:
            pct = round(engage_under / engage_total * 100, 1) if engage_total else None
        except Exception:
            pct = None
    median_lat = None
    if latencies:
        try:
            median_lat = float(statistics.median(latencies))
        except Exception:
            median_lat = None
    return median_err, pct, median_lat


# Columnas fijas para episodes.csv (sin ambigüedad)
EPISODE_CSV_COLUMNS = [
    "episode",
    "kills", "deaths", "assists", "damage",
    "shots", "bursts", "shots_per_kill",
    "time_PATROL", "time_ACQUIRE", "time_ENGAGE", "time_SEARCH", "time_RELOAD", "time_DEAD", "time_STUCK_MANEUVER",
    "episodes_PATROL", "episodes_ACQUIRE", "episodes_ENGAGE", "episodes_SEARCH", "episodes_RELOAD", "episodes_DEAD", "episodes_STUCK_MANEUVER",
    "stuck_total", "stuck_by_time", "stuck_by_motion", "stuck_maneuver_s",
    "acquire_timeouts",
    "paused", "paused_time",
    "dead_time",
    "fps",
    "median_err_x_engage", "pct_engage_under_15",
    "median_latency_e2e_ms",
    "stats_reset",
]


def _num(x, default=0.0):
    """Helper robusto: si x es None -> default, si no float(x) con fallback."""
    if x is None:
        return float(default)
    try:
        return float(x)
    except Exception:
        return float(default)

def _int0(x, default=0):
    if x is None:
        return int(default)
    try:
        return int(x)
    except Exception:
        return int(default)

def compute_episode_metrics(episode_idx: int, run_result: dict, gsi_start_stats: dict, gsi_end_stats: dict, log_path: Path) -> dict[str, Any]:
    """Construye dict fila para episodes.csv. Tolera None en todos los campos."""
    delta, stats_reset = delta_stats(gsi_start_stats, gsi_end_stats)
    kills = delta.get("kills")
    deaths = delta.get("deaths")
    assists = delta.get("assists")
    damage = delta.get("damage")

    shots = run_result.get("shots")
    bursts = run_result.get("bursts")
    shots_per_kill = None
    if kills is not None and kills > 0 and shots is not None:
        try:
            shots_per_kill = round(float(shots) / float(kills), 2)
        except Exception:
            shots_per_kill = None

    # tiempos por estado — toleran None
    state_time = run_result.get("state_time") or {}
    if not isinstance(state_time, dict):
        state_time = {}
    state_episodes = run_result.get("state_episodes") or {}
    if not isinstance(state_episodes, dict):
        state_episodes = {}
    def t_state(name):
        v = state_time.get(name, 0.0)
        return round(_num(v, 0.0), 2)
    def e_state(name):
        v = state_episodes.get(name, 0)
        return _int0(v, 0)

    median_err, pct_under, median_lat = median_and_pct_engage(log_path)

    # stuck_maneuver_s con tolerancia None
    try:
        raw_sms = run_result.get("stuck_maneuver_s", None)
        if raw_sms is None:
            # fallback a state_time STUCK_MANEUVER
            raw_sms = state_time.get("STUCK_MANEUVER", 0.0) if isinstance(state_time, dict) else 0.0
        stuck_maneuver_s_val = round(_num(raw_sms, 0.0), 2)
    except Exception:
        stuck_maneuver_s_val = 0.0

    row = {
        "episode": episode_idx,
        "kills": kills,
        "deaths": deaths,
        "assists": assists,
        "damage": damage,
        "shots": shots,
        "bursts": bursts,
        "shots_per_kill": shots_per_kill,
        "time_PATROL": t_state("PATROL"),
        "time_ACQUIRE": t_state("ACQUIRE"),
        "time_ENGAGE": t_state("ENGAGE"),
        "time_SEARCH": t_state("SEARCH"),
        "time_RELOAD": t_state("RELOAD"),
        "time_DEAD": t_state("DEAD"),
        "time_STUCK_MANEUVER": t_state("STUCK_MANEUVER"),
        "episodes_PATROL": e_state("PATROL"),
        "episodes_ACQUIRE": e_state("ACQUIRE"),
        "episodes_ENGAGE": e_state("ENGAGE"),
        "episodes_SEARCH": e_state("SEARCH"),
        "episodes_RELOAD": e_state("RELOAD"),
        "episodes_DEAD": e_state("DEAD"),
        "episodes_STUCK_MANEUVER": e_state("STUCK_MANEUVER"),
        "stuck_total": run_result.get("stuck_total", run_result.get("stuck")),
        "stuck_by_time": run_result.get("stuck_by_time", 0) if run_result.get("stuck_by_time") is not None else 0,
        "stuck_by_motion": run_result.get("stuck_by_motion", 0) if run_result.get("stuck_by_motion") is not None else 0,
        "stuck_maneuver_s": stuck_maneuver_s_val,
        "acquire_timeouts": run_result.get("acquire_timeouts"),
        "paused": run_result.get("paused"),
        "paused_time": run_result.get("paused_time"),
        "dead_time": round(_num(run_result.get("dead_time", 0.0), 0.0), 2),
        "fps": round(_num(run_result.get("fps", 0.0), 0.0), 2),
        "median_err_x_engage": median_err,
        "pct_engage_under_15": pct_under,
        "median_latency_e2e_ms": median_lat,
        "stats_reset": stats_reset,
    }
    return row


def summarize_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Para cada métrica, n = no-null, media/std/min/max solo sobre esos. Si n=0 todo null."""
    if not rows:
        return {}
    keys = [c for c in EPISODE_CSV_COLUMNS if c != "episode"]
    stats = {}
    for k in keys:
        vals = []
        for r in rows:
            v = r.get(k)
            # stats_reset es bool, lo contamos como 0/1 para stats pero n igual
            if v is not None and v != "":
                try:
                    fv = float(v) if not isinstance(v, bool) else float(int(v))
                    if math.isnan(fv):
                        continue
                    vals.append(fv)
                except Exception:
                    continue
        n = len(vals)
        if n == 0:
            stats[k] = {"mean": None, "std": None, "min": None, "max": None, "n": 0}
        else:
            mean = statistics.mean(vals)
            if n >= 2:
                try:
                    std = statistics.stdev(vals)
                except Exception:
                    std = 0.0
            else:
                std = 0.0
            stats[k] = {
                "mean": round(mean, 3),
                "std": round(std, 3),
                "min": round(min(vals), 3),
                "max": round(max(vals), 3),
                "n": n,
            }
    return stats
