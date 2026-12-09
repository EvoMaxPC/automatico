"""Generación de report.md y compare."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def build_report_md(exp_dir: Path, summary: dict, rows: list[dict]) -> str:
    """Construye markdown del experimento."""
    meta = summary.get("meta", {})
    stats = summary.get("stats", {})
    lines = []
    lines.append(f"# Experimento {meta.get('name','')}")
    lines.append("")
    lines.append(f"**Fecha:** {meta.get('date','')}  ")
    lines.append(f"**Commit:** `{meta.get('commit') or 'n/a'}`  ")
    lines.append(f"**Weights:** `{meta.get('weights','')}`  ")
    lines.append(f"**Episodios:** {meta.get('episodes_completed',0)}/{meta.get('episodes_requested',0)}  ")
    lines.append(f"**Completado:** {'sí' if meta.get('completed') else 'no (cortado por F10)'}  ")
    lines.append("")
    if meta.get('episodes_completed',0) < 3:
        lines.append("> ⚠️ **Aviso:** menos de 3 episodios, la comparación no es confiable.")
        lines.append("")
    # Config efectiva resumida
    cfg = meta.get("config", {})
    if cfg:
        lines.append("## Config efectiva (extracto)")
        lines.append("```yaml")
        # mostrar solo agent relevante
        try:
            import yaml
            # dump solo agent para brevedad
            agent_cfg = cfg.get("agent", cfg)
            lines.append(yaml.safe_dump(agent_cfg, sort_keys=False, allow_unicode=True)[:2000])
        except Exception:
            lines.append(str(cfg)[:2000])
        lines.append("```")
        lines.append("")

    lines.append("## Episodios")
    lines.append("")
    if rows:
        # tabla episodios: episode, kills, shots, fps, etc.
        header = ["ep", "kills", "deaths", "assists", "shots", "kills/shot?", "FPS", "stuck_total", "by_time/by_motion", "med err_x"]
        lines.append("| " + " | ".join(header) + " |")
        lines.append("| " + " | ".join(["---"]*len(header)) + " |")
        for r in rows:
            lines.append(f"| {r.get('episode')} | {r.get('kills')} | {r.get('deaths')} | {r.get('assists')} | {r.get('shots')} | {r.get('shots_per_kill')} | {r.get('fps')} | {r.get('stuck_total')} | {r.get('stuck_by_time')}/{r.get('stuck_by_motion')} | {r.get('median_err_x_engage')} |")
        lines.append("")
    lines.append("## Resumen (media ± std, min/max)")
    lines.append("")
    if stats:
        lines.append("| métrica | mean | std | min | max | n |")
        lines.append("|---|---|---|---|---|---|")
        for k, v in sorted(stats.items()):
            mean = v.get("mean")
            if mean is None:
                continue
            # solo mostrar algunas clave para brevedad, pero incluir todas numéricas
            lines.append(f"| {k} | {mean} | {v.get('std')} | {v.get('min')} | {v.get('max')} | {v.get('n')} |")
        lines.append("")
    lines.append(f"Artifacts en `{exp_dir}`")
    return "\n".join(lines)


def compare_summaries(dir_a: Path, dir_b: Path) -> str:
    """Lee summary.json de dos experimentos y genera tabla comparativa."""
    def load_summary(p: Path) -> dict:
        sj = p / "summary.json"
        if not sj.exists():
            # puede ser que p sea directamente summary.json
            if p.is_file() and p.suffix == ".json":
                sj = p
            else:
                raise FileNotFoundError(f"no existe {sj}")
        return json.loads(sj.read_text(encoding="utf-8"))
    try:
        sum_a = load_summary(dir_a)
        sum_b = load_summary(dir_b)
    except Exception as e:
        return f"Error cargando summaries: {e}"

    stats_a = sum_a.get("stats", {})
    stats_b = sum_b.get("stats", {})
    meta_a = sum_a.get("meta", {})
    meta_b = sum_b.get("meta", {})

    # union de keys
    all_keys = sorted(set(list(stats_a.keys()) + list(stats_b.keys())))

    lines = []
    lines.append(f"# Comparación {dir_a.name} vs {dir_b.name}")
    lines.append("")
    # aviso si <3 episodios
    n_a = meta_a.get("episodes_completed", meta_a.get("episodes", 0))
    n_b = meta_b.get("episodes_completed", meta_b.get("episodes", 0))
    low_n_metrics = []
    try:
        for k in all_keys:
            na = stats_a.get(k, {}).get("n", 0)
            nb = stats_b.get(k, {}).get("n", 0)
            # considerar solo métricas con al menos un mean (comparables)
            va = stats_a.get(k, {}).get("mean")
            vb = stats_b.get(k, {}).get("mean")
            if va is None and vb is None:
                continue
            if (isinstance(na, int) and na < 3) or (isinstance(nb, int) and nb < 3):
                low_n_metrics.append(k)
    except Exception:
        pass
    if (isinstance(n_a, int) and n_a < 3) or (isinstance(n_b, int) and n_b < 3):
        lines.append("> ⚠️ Menos de 3 episodios por lado, la comparación no es confiable.")
        lines.append("")
    if low_n_metrics:
        # mostrar métricas con n<3
        lines.append(f"> ⚠️ Métricas con n<3 en algún lado (poco confiables): {', '.join(sorted(low_n_metrics)[:10])}{'...' if len(low_n_metrics)>10 else ''}")
        lines.append("")
    lines.append(f"**A:** `{dir_a}` ({n_a} ep)  ")
    lines.append(f"**B:** `{dir_b}` ({n_b} ep)  ")
    lines.append("")
    lines.append("| métrica | A (mean) | B (mean) | diff (B-A) | diff % |")
    lines.append("|---|---|---|---|---|")
    for k in all_keys:
        va = stats_a.get(k, {}).get("mean")
        vb = stats_b.get(k, {}).get("mean")
        if va is None and vb is None:
            continue
        # solo comparar numéricos
        if va is None:
            diff = None
            diff_pct = None
            va_str = "null"
            vb_str = f"{vb}"
        elif vb is None:
            diff = None
            diff_pct = None
            va_str = f"{va}"
            vb_str = "null"
        else:
            try:
                diff = round(float(vb) - float(va), 3)
                if float(va) != 0:
                    diff_pct = round((float(vb)-float(va))/abs(float(va))*100, 1)
                else:
                    diff_pct = None
                va_str = f"{va}"
                vb_str = f"{vb}"
                diff_str = f"{diff}"
                pct_str = f"{diff_pct}%" if diff_pct is not None else "—"
            except Exception:
                continue
            lines.append(f"| {k} | {va_str} | {vb_str} | {diff_str} | {pct_str} |")
            continue
        # caso con nulls
        lines.append(f"| {k} | {va_str} | {vb_str} | — | — |")
    lines.append("")
    lines.append(f"*A commit `{meta_a.get('commit')}` weights `{meta_a.get('weights')}`*")
    lines.append(f"*B commit `{meta_b.get('commit')}` weights `{meta_b.get('weights')}`*")
    return "\n".join(lines)
