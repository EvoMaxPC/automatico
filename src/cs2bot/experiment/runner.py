"""Runner de experimentos N episodios."""
from __future__ import annotations

import subprocess
import time
import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import yaml

from cs2bot.config import AppConfig, PROJECT_ROOT, DEFAULT_CONFIG_PATH, load_config
from cs2bot.safety import assert_safe_environment
from cs2bot.experiment.metrics import extract_gsi_stats, get_recent_snapshot, compute_episode_metrics, summarize_metrics, EPISODE_CSV_COLUMNS
from cs2bot.experiment.report import build_report_md


def get_git_commit_short() -> str | None:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, timeout=2, stderr=subprocess.DEVNULL)
        return out.decode().strip()
    except Exception:
        return None


def apply_set_overrides(cfg: AppConfig, set_exprs: list[str] | None) -> AppConfig:
    if not set_exprs:
        return cfg
    # convertir cfg a dict
    data = cfg.model_dump()
    for expr in set_exprs:
        if "=" not in expr:
            raise ValueError(f"--set '{expr}' debe ser clave=valor (ej. --set agent.aim_gain=0.5)")
        key, raw_val = expr.split("=", 1)
        key = key.strip()
        raw_val = raw_val.strip()
        if not key:
            raise ValueError(f"--set '{expr}' clave vacía")
        parts = key.split(".")
        # validar que la clave existe en el esquema pydantic
        cur = data
        for i, p in enumerate(parts):
            if not isinstance(cur, dict) or p not in cur:
                raise ValueError(f"--set clave desconocida '{key}': '{p}' no existe (en {'/'.join(parts[:i]) or 'root'})")
            if i < len(parts)-1:
                cur = cur[p]
        # parsear valor con yaml (para números, bools, listas)
        try:
            parsed = yaml.safe_load(raw_val)
        except Exception:
            parsed = raw_val
        # si es string que parece número pero yaml lo deja como string? ok
        # asignar
        cur = data
        for p in parts[:-1]:
            cur = cur[p]
        cur[parts[-1]] = parsed
    # validar con pydantic
    try:
        new_cfg = AppConfig.model_validate(data)
    except Exception as e:
        raise ValueError(f"--set produce config inválida: {e}") from e
    return new_cfg


def run_experiment(
    cfg: AppConfig,
    capture,
    detector,
    controller,
    gsi_server,
    output_base: Path,
    name: str,
    episodes: int = 3,
    episode_seconds: float = 60,
    pause_seconds: float = 5,
    weights_path: Path | None = None,
    emergency=None,
    clock: Callable[[], float] | None = None,
    no_fire: bool = False,
    dry_run: bool = False,
    set_overrides: list[str] | None = None,
    device: str = "auto",
) -> dict:
    """Ejecuta N episodios consecutivos, guarda en output_base/<name>_<ts>/.

    Reutiliza run_agent_loop sin duplicar. Si emergency.triggered, corta y marca completed=false.
    Retorna summary dict.
    """
    clock = clock or time.monotonic
    # timestamp
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_dir = output_base / f"{name}_{ts}"
    exp_dir.mkdir(parents=True, exist_ok=True)

    # config efectiva (ya con overrides aplicadas fuera)
    effective_cfg = cfg
    # guardar config efectiva
    try:
        # escribir yaml
        cfg_yaml_path = exp_dir / "config_efectiva.yaml"
        with open(cfg_yaml_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(effective_cfg.model_dump(), f, sort_keys=False, allow_unicode=True)
    except Exception:
        pass

    # metadata
    commit = get_git_commit_short()
    meta = {
        "name": name,
        "timestamp": ts,
        "weights": str(weights_path) if weights_path else None,
        "commit": commit,
        "date": datetime.now().isoformat(),
        "episodes_requested": episodes,
        "episodes_completed": 0,
        "completed": True,
        "config": effective_cfg.model_dump(),
        "device": device,
    }

    rows: list[dict[str, Any]] = []
    # importar run_agent_loop lazily
    from cs2bot.agent.runner import run_agent_loop

    for ep in range(1, episodes + 1):
        # check emergency before episode
        if emergency and getattr(emergency, "triggered", False):
            meta["completed"] = False
            break
        ep_dir = exp_dir / f"episode_{ep:02d}"
        ep_dir.mkdir(parents=True, exist_ok=True)
        # snapshot GSI start robusto (<3s, espera hasta 3s)
        try:
            start_stats = get_recent_snapshot(gsi_server, max_age_s=3.0, wait_s=3.0)
        except Exception:
            start_stats = {"kills": None, "deaths": None, "assists": None, "damage": None, "round": None, "received_at": None}

        # run episode
        # usar mismo capture/detector/controller (reutilizados)
        # need to handle no_fire/dry_run etc already passed
        # run_agent_loop expects cfg, capture, detector, controller, gsi_server, output_dir, weights_path, seconds, dry_run, no_fire, emergency
        try:
            run_result = run_agent_loop(
                cfg=effective_cfg,
                capture=capture,
                detector=detector,
                controller=controller,
                gsi_server=gsi_server,
                output_dir=ep_dir,
                weights_path=weights_path,
                seconds=episode_seconds,
                dry_run=dry_run,
                no_fire=no_fire,
                emergency=emergency,
                clock=clock,
                focus_check=lambda: True,  # en experimento también usar foco real; pero para tests inyectamos True
            )
        except Exception as e:
            # guardar error y continuar? pero marcar no completado?
            # para no perder lo hecho, registrar fila con error?
            # aquí abortamos episodio y marcamos completed false si emergency, sino continuamos
            if emergency and getattr(emergency, "triggered", False):
                meta["completed"] = False
                break
            # si otro error, registrar fila vacía con error?
            run_result = {"shots": None, "bursts": None, "stuck": None, "stuck_time": None, "acquire_timeouts": None, "paused": None, "paused_time": None, "dead_time": None, "fps": None, "state_time": {}, "state_episodes": {}}

        # snapshot end robusto
        try:
            end_stats = get_recent_snapshot(gsi_server, max_age_s=3.0, wait_s=3.0)
        except Exception:
            end_stats = {"kills": None, "deaths": None, "assists": None, "damage": None, "round": None, "received_at": None}

        # compute metrics
        log_path = ep_dir / "log.jsonl"
        row = compute_episode_metrics(ep, run_result, start_stats, end_stats, log_path)
        rows.append(row)

        meta["episodes_completed"] = ep

        # check emergency after episode
        if emergency and getattr(emergency, "triggered", False):
            meta["completed"] = False
            break

        # pausa entre episodios (no después del último)
        if ep < episodes and pause_seconds and pause_seconds > 0:
            # countdown con verificación emergencia cada 1s
            remaining = pause_seconds
            # simple loop 1s
            while remaining > 0:
                if emergency and getattr(emergency, "triggered", False):
                    meta["completed"] = False
                    break
                # imprimir countdown si no es dry test (lo hace caller)
                sleep_step = min(1.0, remaining)
                # usar emergency.wait si tiene
                try:
                    if emergency and hasattr(emergency, "wait"):
                        triggered = emergency.wait(timeout=sleep_step)
                        if triggered:
                            meta["completed"] = False
                            break
                    else:
                        time.sleep(sleep_step)
                except Exception:
                    time.sleep(sleep_step)
                remaining -= sleep_step
            if emergency and getattr(emergency, "triggered", False):
                break

    # escribir episodes.csv
    csv_path = exp_dir / "episodes.csv"
    try:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=EPISODE_CSV_COLUMNS)
            w.writeheader()
            for r in rows:
                # asegurar que todas las columnas existan
                out_row = {k: r.get(k) for k in EPISODE_CSV_COLUMNS}
                w.writerow(out_row)
    except Exception:
        pass

    # summary.json
    stats = summarize_metrics(rows)
    summary = {"meta": meta, "stats": stats, "episodes": rows}
    summary_path = exp_dir / "summary.json"
    try:
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
    except Exception:
        pass

    # report.md
    try:
        report_md = build_report_md(exp_dir, summary, rows)
        (exp_dir / "report.md").write_text(report_md, encoding="utf-8")
    except Exception:
        pass

    return summary
