"""Sweep paramétrico."""
from __future__ import annotations
import csv
import json
import time
from pathlib import Path
from datetime import datetime
from typing import List

from cs2bot.config import AppConfig
from cs2bot.experiment.runner import apply_set_overrides


def run_sweep(
    cfg: AppConfig,
    capture,
    detector,
    controller,
    gsi_server,
    output_base: Path,
    name: str,
    param: str,
    values: List[str],
    episodes: int,
    episode_seconds: float,
    pause_seconds: float = 2.0,
    weights_path: Path | None = None,
    emergency=None,
    clock=None,
    no_fire: bool = False,
    dry_run: bool = False,
    device: str = "auto",
) -> Path:
    """Ejecuta sweep secuencial, retorna carpeta sweep."""
    from cs2bot.experiment.runner import run_experiment

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    sweep_dir = output_base / f"{name}_sweep_{ts}"
    sweep_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for val in values:
        if emergency and getattr(emergency, "triggered", False):
            break
        # override
        expr = f"{param}={val}"
        try:
            cfg_val = apply_set_overrides(cfg, [expr])
        except Exception as e:
            # guardar error y continuar
            results.append({"param": param, "value": val, "error": str(e)})
            continue
        exp_name = f"{name}_{param.replace('.','_')}_{str(val).replace('.','p')}"
        # subcarpeta para este valor dentro de sweep_dir
        # usar run_experiment con output_base = sweep_dir
        try:
            summary = run_experiment(
                cfg=cfg_val,
                capture=capture,
                detector=detector,
                controller=controller,
                gsi_server=gsi_server,
                output_base=sweep_dir,
                name=exp_name,
                episodes=episodes,
                episode_seconds=episode_seconds,
                pause_seconds=pause_seconds,
                weights_path=weights_path,
                emergency=emergency,
                clock=clock,
                no_fire=no_fire,
                dry_run=dry_run,
                set_overrides=[expr],
                device=device,
            )
            # extraer métricas para tabla
            stats = summary.get("stats", {})
            # episodios rows
            rows = summary.get("episodes", [])
            # promedio kills etc
            avg_kills = stats.get("avg_kills", 0) if isinstance(stats, dict) else 0
            avg_deaths = stats.get("avg_deaths", 0) if isinstance(stats, dict) else 0
            # intentar extraer de rows si stats vacío
            if not stats and rows:
                kills = [r.get("kills") for r in rows if r.get("kills") is not None]
                deaths = [r.get("deaths") for r in rows if r.get("deaths") is not None]
                avg_kills = sum(kills)/len(kills) if kills else 0
                avg_deaths = sum(deaths)/len(deaths) if deaths else 0
            # disparos
            shots = sum(r.get("shots", 0) for r in rows if r.get("shots") is not None)
            shots_per_kill = (shots / avg_kills) if avg_kills else 0
            # mediana |err_x| y % ENGAGE<15px
            # necesita log parsing
            # buscar ep dirs
            log_errs = []
            engage_total = 0
            engage_close = 0
            stucks = 0
            fps_vals = []
            for r in rows:
                # r tiene log_path? No, buscar en sweep_dir
                pass
            # fallback: leer logs de cada experimento subcarpeta
            exp_subdirs = list(sweep_dir.glob(f"{exp_name}_*"))
            for sd in exp_subdirs:
                for ep_dir in sd.glob("episode_*"):
                    log_path = ep_dir / "log.jsonl"
                    if log_path.exists():
                        try:
                            for line in log_path.read_text(encoding="utf-8").splitlines():
                                if not line.strip():
                                    continue
                                e = json.loads(line)
                                if e.get("err_x") is not None:
                                    log_errs.append(abs(float(e.get("err_x"))))
                                if e.get("state") == "ENGAGE":
                                    engage_total += 1
                                    if e.get("err_x") is not None and abs(float(e.get("err_x"))) < 15:
                                        engage_close += 1
                        except Exception:
                            pass
                    # fps from resumen
                    resumen = ep_dir / "resumen.txt"
                    if resumen.exists():
                        try:
                            for l in resumen.read_text(encoding="utf-8").splitlines():
                                if "FPS e2e" in l:
                                    try:
                                        fps = float(l.split(":")[1].strip().split()[0])
                                        fps_vals.append(fps)
                                    except Exception:
                                        pass
                        except Exception:
                            pass
                # stuck from summary stats
            pct_engage_close = (engage_close / engage_total * 100) if engage_total else 0
            med_err = sorted(log_errs)[len(log_errs)//2] if log_errs else 0
            avg_fps = sum(fps_vals)/len(fps_vals) if fps_vals else 0
            # atascos total
            stucks = sum(r.get("stuck", 0) for r in rows if r.get("stuck") is not None)
            results.append({
                "value": val,
                "kills": avg_kills,
                "deaths": avg_deaths,
                "shots": shots,
                "shots_per_kill": shots_per_kill,
                "med_err": med_err,
                "pct_engage_close": pct_engage_close,
                "stucks": stucks,
                "fps": avg_fps,
                "exp_dir": str(sweep_dir / exp_name) if exp_subdirs else str(sweep_dir),
            })
        except Exception as e:
            results.append({"param": param, "value": val, "error": str(e)})

    # generar sweep.md
    md_lines = [f"# Sweep {param} valores {', '.join(map(str, values))}", f"Fecha: {datetime.now().isoformat()}", ""]
    if episodes < 5:
        md_lines.append(f"> Aviso: n pequeño ({episodes} episodios por valor), resultados con alta varianza")
        md_lines.append("")
    md_lines.append("| valor | kills | muertes | disparos | shots/kill | mediana |err_x| | %ENGAGE<15px | atascos | FPS |")
    md_lines.append("|---|---|---|---|---|---|---|---|---|")
    # determinar mejor: max kills, desempate menor med_err
    best = None
    if results:
        # filtrar con kills
        candidates = [r for r in results if "kills" in r and "error" not in r]
        if candidates:
            best = max(candidates, key=lambda r: (float(r.get("kills",0)), -float(r.get("med_err",999))))
    for r in results:
        if "error" in r:
            md_lines.append(f"| {r['value']} | error | {r['error']} | | | | | | |")
        else:
            mark = " **mejor**" if best and r["value"]==best["value"] else ""
            md_lines.append(f"| {r['value']}{mark} | {r.get('kills',0):.1f} | {r.get('deaths',0):.1f} | {r.get('shots',0)} | {r.get('shots_per_kill',0):.1f} | {r.get('med_err',0):.1f} | {r.get('pct_engage_close',0):.0f}% | {r.get('stucks',0)} | {r.get('fps',0):.1f} |")
    if emergency and getattr(emergency, "triggered", False):
        md_lines.append("")
        md_lines.append("> Cortado por F10")
    md_path = sweep_dir / "sweep.md"
    try:
        md_path.write_text("\n".join(md_lines)+"\n", encoding="utf-8")
    except Exception:
        pass
    return sweep_dir
