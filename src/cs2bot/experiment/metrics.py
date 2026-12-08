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
    player.state.round_totaldmg (daño por ronda), etc.
    Si no existen, devuelve None y se documenta no inventar.
    """
    if gs is None:
        return {"kills": None, "deaths": None, "assists": None, "damage": None}
    try:
        # match_stats
        ms = {}
        if getattr(gs, "player", None) is not None:
            ms = getattr(gs.player, "match_stats", {}) or {}
        kills = ms.get("kills") if isinstance(ms, dict) else None
        deaths = ms.get("deaths") if isinstance(ms, dict) else None
        assists = ms.get("assists") if isinstance(ms, dict) else None
        # damage: probar varios lugares
        damage = None
        if getattr(gs, "player", None) is not None and getattr(gs.player, "state", None) is not None:
            st = gs.player.state
            # round_totaldmg es el más común en sample
            for attr in ("round_totaldmg", "damage", "total_damage", "round_damage"):
                if hasattr(st, attr):
                    v = getattr(st, attr)
                    if v is not None:
                        damage = v
                        break
                # también dict-like?
                if isinstance(st, dict) and attr in st:
                    damage = st[attr]
                    break
        # asegurar que sean int/float o None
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
        return {"kills": norm(kills), "deaths": norm(deaths), "assists": norm(assists), "damage": norm(damage)}
    except Exception:
        return {"kills": None, "deaths": None, "assists": None, "damage": None}


def delta_stats(start: dict, end: dict) -> dict[str, Any]:
    """Delta end-start si ambos no None, sino None."""
    out = {}
    for k in ("kills", "deaths", "assists", "damage"):
        s = start.get(k)
        e = end.get(k)
        if s is None or e is None:
            out[k] = None
        else:
            try:
                out[k] = int(e) - int(s)
            except Exception:
                out[k] = None
    return out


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


# Columnas fijas para episodes.csv
EPISODE_CSV_COLUMNS = [
    "episode",
    "kills", "deaths", "assists", "damage",
    "shots", "bursts", "shots_per_kill",
    "time_PATROL", "time_ACQUIRE", "time_ENGAGE", "time_SEARCH", "time_RELOAD", "time_DEAD", "time_STUCK_MANEUVER",
    "episodes_PATROL", "episodes_ACQUIRE", "episodes_ENGAGE", "episodes_SEARCH", "episodes_RELOAD", "episodes_DEAD", "episodes_STUCK_MANEUVER",
    "stuck", "stuck_time",
    "acquire_timeouts",
    "paused", "paused_time",
    "dead_time",
    "fps",
    "median_err_x_engage", "pct_engage_under_15",
    "median_latency_e2e_ms",
]


def compute_episode_metrics(episode_idx: int, run_result: dict, gsi_start_stats: dict, gsi_end_stats: dict, log_path: Path) -> dict[str, Any]:
    """Construye dict fila para episodes.csv."""
    delta = delta_stats(gsi_start_stats, gsi_end_stats)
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

    # tiempos por estado
    state_time = run_result.get("state_time", {}) or {}
    state_episodes = run_result.get("state_episodes", {}) or {}
    # helper para obtener time/episodios con default 0
    def t_state(name):
        return round(float(state_time.get(name, 0.0)), 2)
    def e_state(name):
        return int(state_episodes.get(name, 0))

    median_err, pct_under, median_lat = median_and_pct_engage(log_path)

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
        "stuck": run_result.get("stuck"),
        "stuck_time": run_result.get("stuck"),  # alias, mismo contador como en runner
        "acquire_timeouts": run_result.get("acquire_timeouts"),
        "paused": run_result.get("paused"),
        "paused_time": run_result.get("paused_time"),
        "dead_time": round(float(run_result.get("dead_time", 0.0)), 2),
        "fps": round(float(run_result.get("fps", 0.0)), 2),
        "median_err_x_engage": median_err,
        "pct_engage_under_15": pct_under,
        "median_latency_e2e_ms": median_lat,
    }
    return row


def summarize_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Para cada métrica numérica, calcula mean/std/min/max ignorando None."""
    if not rows:
        return {}
    # todos los keys excepto episode
    keys = [c for c in EPISODE_CSV_COLUMNS if c != "episode"]
    stats = {}
    for k in keys:
        vals = []
        for r in rows:
            v = r.get(k)
            if v is not None:
                try:
                    # no contar strings
                    fv = float(v)
                    # excluir NaN
                    if math.isnan(fv):
                        continue
                    vals.append(fv)
                except Exception:
                    continue
        if not vals:
            stats[k] = {"mean": None, "std": None, "min": None, "max": None, "count": 0, "n": len(rows)}
        else:
            mean = statistics.mean(vals)
            # std: 0 si solo 1 valor
            if len(vals) >= 2:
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
                "count": len(vals),
                "n": len(rows),
            }
    return stats
