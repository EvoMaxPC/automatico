"""BLOQUE C - sesión con preflight, countdown, corrida real y paste_me.txt (≤80 líneas). No envía teclas a CS2."""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Callable

from cs2bot.config import AppConfig


def _short_commit_hash() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, timeout=2)
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


def _versions_line() -> str:
    import platform as pf

    py = pf.python_version()
    torch_v = None
    try:
        import torch

        torch_v = torch.__version__
    except Exception:
        pass
    return f"python {py} torch {torch_v or 'no'}"


def build_paste_content(
    cfg: AppConfig,
    out_dir: Path,
    preflight_results: list | None = None,
    resumen_text: str | None = None,
    diagnostico_text: str | None = None,
    gsi_deltas: dict | None = None,
    engage_lines: list[str] | None = None,
) -> str:
    lines: list[str] = []
    lines.append(f"# paste_me.txt — sesión {out_dir.name}")
    lines.append(f"# Fecha: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"# Commit: {_short_commit_hash()}")
    lines.append(f"# Versiones: {_versions_line()}")
    lines.append(f"# Preparación manual de la partida: ver README")
    lines.append("")
    if preflight_results:
        lines.append("# Preflight:")
        for r in preflight_results[:8]:
            # una línea por ítem
            lines.append(f"#  {r.get('name','?')}: {r.get('status','?')} — {r.get('detail','')}")
        lines.append("")
    # valores efectivos claves agent.* relevantes
    try:
        a = cfg.agent
        keys = ["aim_gain", "aim_settle_ms", "conf_acquire", "conf_keep", "stuck_motion_thresh", "stuck_time_s", "stuck_retreat_s", "stuck_advance_s", "lead_enabled", "lead_max_px", "fire_tolerance_frac", "fire_min_tolerance_px", "fov_h_deg", "counts_per_px_x", "counts_per_px_y", "burst_max", "shot_interval_ms", "target_hold_s", "switch_target_px"]
        lines.append("# Agent efectivos:")
        for k in keys:
            v = getattr(a, k, None)
            lines.append(f"#  {k}={v}")
        lines.append("")
    except Exception:
        pass

    # resumen y diagnostico completos pero recortando si es largo
    if resumen_text:
        lines.append("# --- resumen.txt ---")
        for l in resumen_text.splitlines():
            lines.append(l)
        lines.append("# --- fin resumen ---")
        lines.append("")
    if diagnostico_text:
        lines.append("# --- diagnostico.txt ---")
        for l in diagnostico_text.splitlines():
            lines.append(l)
        lines.append("# --- fin diagnostico ---")
        lines.append("")

    # deltas GSI
    lines.append("# GSI deltas:")
    if gsi_deltas:
        lines.append(f"#  kills delta={gsi_deltas.get('kills')} deaths delta={gsi_deltas.get('deaths')} assists delta={gsi_deltas.get('assists')}")
    else:
        lines.append("#  kills delta=null deaths delta=null assists delta=null")
    lines.append("")

    # 10 primeras líneas ENGAGE del log
    if engage_lines:
        lines.append("# ENGAGE log (t, dets_raw, dets_filt, err_x, err_y, mouse_dx, mouse_dy, fire_reason, aim_reason, frame_repeated):")
        for el in engage_lines[:10]:
            lines.append(el)
        if len(engage_lines) > 10:
            lines.append(f"# ... y {len(engage_lines)-10} líneas más recortadas")
        lines.append("")

    lines.append(f"# Output: {out_dir}")
    # ≤80 líneas, recortar con aviso
    if len(lines) > 80:
        # mantener header y tail, recortar medio
        keep_head = 30
        keep_tail = 5
        truncated = len(lines) - keep_head - keep_tail
        lines = lines[:keep_head] + [f"# ... recortado {truncated} líneas por límite 80 ..."] + lines[-keep_tail:]
    # asegurar no exec
    for i, l in enumerate(lines):
        if "exec cs2bot" in l.lower() or "bot_kick" in l.lower() or "mp_restartgame" in l.lower():
            # no debería pasar, reemplazar
            lines[i] = "# (comando CS2 omitido: ver README)"
    return "\n".join(lines) + "\n"


def run_session(
    cfg: AppConfig,
    output_base: Path,
    name: str = "session",
    seconds: float = 120.0,
    no_fire: bool = False,
    preflight_fn: Callable | None = None,
    run_fn: Callable | None = None,
    focus_check: Callable[[], bool] | None = None,
    clock: Callable[[], float] = time.monotonic,
    countdown_s: int = 5,
    capture=None,
    detector=None,
    controller=None,
    gsi_server=None,
    weights_path: Path | None = None,
    dry_run: bool = False,
) -> Path:
    """Ejecuta preflight (aborta si FALTA salvo --force implícito por caller), countdown real, UNA corrida real vía run_agent_loop, genera diagnostico.txt y paste_me.txt."""
    import datetime
    from pathlib import Path as P

    output_base = Path(output_base)
    output_base.mkdir(parents=True, exist_ok=True)

    # 1) preflight
    if preflight_fn is not None:
        results = preflight_fn(cfg, focus_check=focus_check)
    else:
        from cs2bot.preflight import run_preflight

        results = run_preflight(cfg, focus_check=focus_check)

    has_falta = any(r.get("status") == "FALTA" for r in results)
    if has_falta:
        # caller puede haber decidido --force y no llamar con FALTA; aquí abortamos siempre
        raise SystemExit(f"preflight FALTA: abortar sesión ({[r['name'] for r in results if r['status']=='FALTA']})")

    # 2) cuenta regresiva real
    for i in range(countdown_s, 0, -1):
        print(f"Cuenta regresiva: {i}s — enfocá CS2 (session no envía teclas)")
        time.sleep(1)

    # 3) corrida real: reutiliza run_agent_loop (no dummies)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out = output_base / f"{ts}_{name}"
    out.mkdir(parents=True, exist_ok=True)

    # snapshot GSI inicial
    gsi_start = None
    try:
        if gsi_server and hasattr(gsi_server, "latest"):
            gs = gsi_server.latest()
            if gs and hasattr(gs, "player"):
                ms = getattr(gs.player, "match_stats", None)
                if isinstance(ms, dict):
                    gsi_start = dict(ms)
    except Exception:
        pass

    # elegir runner: si caller pasó run_fn usarlo (tests), sino real
    if run_fn is not None:
        # run_fn debe escribir log.jsonl + resumen.txt reales (no dummy)
        run_fn(cfg, output_dir=out, seconds=seconds, focus_check=focus_check, capture=capture, detector=detector, controller=controller, gsi_server=gsi_server, weights_path=weights_path, dry_run=dry_run, no_fire=no_fire, clock=clock)
    else:
        # corrida real vía run_agent_loop
        from cs2bot.agent.runner import run_agent_loop
        from cs2bot.capture.screen import ScreenCapture
        from cs2bot.vision.detector import Detector, UltralyticsBackend

        cap = capture
        det = detector
        ctrl = controller
        # init lazy si no se pasaron
        created_cap = False
        if cap is None:
            cap = ScreenCapture(cfg)
            created_cap = True
        if det is None:
            # intentar backend real si hay pesos
            try:
                backend = UltralyticsBackend(weights=str(weights_path or "models/v1.pt"), conf=cfg.agent.conf_acquire, imgsz=cfg.agent.imgsz)
            except Exception:
                # sin modelo, detector vacío
                class _EmptyDet:
                    fps = 0
                    avg_latency_ms = 0

                    def predict(self, f):
                        return []

                backend = _EmptyDet()
            det = Detector(backend) if hasattr(backend, "predict") and not isinstance(backend, type(None)) else backend
        if ctrl is None:
            from cs2bot.control.controller import build_controller

            ctrl = build_controller(cfg, dry_run=dry_run)

        try:
            run_agent_loop(
                cfg=cfg,
                capture=cap,
                detector=det,
                controller=ctrl,
                gsi_server=gsi_server,
                output_dir=out,
                seconds=seconds,
                dry_run=dry_run,
                no_fire=no_fire,
                clock=clock,
                focus_check=focus_check,
            )
        finally:
            if created_cap:
                try:
                    cap.close()
                except Exception:
                    pass

    # 4) recolectar resumen.txt, diagnostico.txt, log ENGAGE, GSI deltas
    resumen_text = None
    try:
        p = out / "resumen.txt"
        if p.exists():
            resumen_text = p.read_text(encoding="utf-8")
    except Exception:
        pass
    diagnostico_text = None
    try:
        p2 = out / "diagnostico.txt"
        if p2.exists():
            diagnostico_text = p2.read_text(encoding="utf-8")
        else:
            # generar si no existe
            from cs2bot.diagnostics import generate_diagnostics

            diagnostico_text = generate_diagnostics(out, cfg, summary={})
    except Exception:
        pass

    gsi_end = None
    try:
        if gsi_server and hasattr(gsi_server, "latest"):
            gs2 = gsi_server.latest()
            if gs2 and hasattr(gs2.player, "match_stats") and isinstance(gs2.player.match_stats, dict):
                gsi_end = dict(gs2.player.match_stats)
    except Exception:
        pass
    gsi_deltas = None
    if gsi_start is not None and gsi_end is not None:
        try:
            gsi_deltas = {
                "kills": (gsi_end.get("kills", 0) - gsi_start.get("kills", 0)),
                "deaths": (gsi_end.get("deaths", 0) - gsi_start.get("deaths", 0)),
                "assists": (gsi_end.get("assists", 0) - gsi_start.get("assists", 0)),
            }
        except Exception:
            gsi_deltas = None

    engage_lines: list[str] = []
    try:
        lp = out / "log.jsonl"
        if lp.exists():
            for line in lp.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    e = json.loads(line)
                except Exception:
                    continue
                if e.get("state") == "ENGAGE":
                    t = e.get("t")
                    dr = e.get("dets_raw")
                    df = e.get("dets_filt")
                    ex = e.get("err_x")
                    ey = e.get("err_y")
                    md = e.get("action", {}).get("mouse_dx")
                    mdy = e.get("action", {}).get("mouse_dy")
                    fr = e.get("fire_reason")
                    ar = e.get("aim_reason")
                    frp = e.get("frame_repeated")
                    engage_lines.append(f"{t} {dr} {df} {ex} {ey} {md} {mdy} {fr} {ar} {frp}")
                if len(engage_lines) >= 200:  # limitar lectura
                    break
    except Exception:
        pass

    # 5) paste_me.txt
    content = build_paste_content(cfg, out, preflight_results=results, resumen_text=resumen_text, diagnostico_text=diagnostico_text, gsi_deltas=gsi_deltas, engage_lines=engage_lines)
    (out / "paste_me.txt").write_text(content, encoding="utf-8")
    (out / "README.md").write_text(f"# {name}\nSesión {ts}\nPreparación manual de la partida: ver README\n", encoding="utf-8")
    return out
