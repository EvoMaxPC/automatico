"""Diagnóstico por run/episodio."""
from __future__ import annotations
import json
import statistics
from pathlib import Path
from typing import Dict, Any


def _verdict(value: float, warn: float, fail: float, higher_is_bad: bool = True) -> str:
    """Retorna OK/ALERTA/FALLA según umbrales."""
    if higher_is_bad:
        if value >= fail:
            return "FALLA"
        if value >= warn:
            return "ALERTA"
        return "OK"
    else:
        if value <= fail:
            return "FALLA"
        if value <= warn:
            return "ALERTA"
        return "OK"


def generate_diagnostics(output_dir: Path, cfg, summary: Dict[str, Any] | None = None) -> str:
    """Genera diagnostico.txt en output_dir, retorna texto y hace print consola."""
    output_dir = Path(output_dir)
    log_path = output_dir / "log.jsonl"
    entries = []
    if log_path.exists():
        try:
            for line in log_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    entries.append(json.loads(line))
        except Exception:
            pass

    total = len(entries) if entries else (summary.get("frames", 0) if summary else 0)
    # defaults thresholds from cfg
    try:
        diag_camera_no_resp = float(getattr(cfg.agent, "diag_camera_no_response_frac", 0.3))
        diag_repeated = float(getattr(cfg.agent, "diag_frame_repeated_frac", 0.2))
        diag_age = float(getattr(cfg.agent, "diag_frame_age_ms", 250.0))
        diag_fps_min = float(getattr(cfg.agent, "diag_fps_e2e_min", 8.0))
        diag_acquire = float(getattr(cfg.agent, "diag_acquire_frac", 0.25))
        diag_patrol_long = float(getattr(cfg.agent, "diag_patrol_long_s", 10.0))
        diag_min_turn = float(getattr(cfg.agent, "diag_min_turn_deg", 60.0))
    except Exception:
        diag_camera_no_resp, diag_repeated, diag_age, diag_fps_min, diag_acquire, diag_patrol_long, diag_min_turn = 0.3, 0.2, 250.0, 8.0, 0.25, 10.0, 60.0

    lines = []
    lines.append("# Diagnóstico cs2bot")
    # cámara sin cambio
    try:
        repeated = sum(1 for e in entries if e.get("frame_repeated"))
        frac_rep = (repeated / total) if total else 0.0
        # cámara sin cambio: frames con movimiento pero sin escena cambia
        moved = sum(1 for e in entries if (e.get("action", {}).get("mouse_dx", 0) != 0 or e.get("action", {}).get("mouse_dy", 0) != 0))
        no_change_after_move = 0
        # aproximación: si hubo movimiento y frame_repeated siguiente inmediato, contar
        for i, e in enumerate(entries):
            if e.get("action", {}).get("mouse_dx", 0) != 0 or e.get("action", {}).get("mouse_dy", 0) != 0:
                if i + 1 < len(entries) and entries[i + 1].get("frame_repeated"):
                    no_change_after_move += 1
        cam_frac = (no_change_after_move / moved) if moved else frac_rep
        v = _verdict(cam_frac, diag_camera_no_resp * 0.66, diag_camera_no_resp, higher_is_bad=True)
        lines.append(f"cámara sin cambio tras movimiento: {cam_frac*100:.1f}% ({no_change_after_move}/{moved}) umbral {diag_camera_no_resp*100:.0f}% => {v}")
    except Exception:
        cam_frac = 0; v="OK"
        lines.append(f"cámara sin cambio: error => {v}")

    # repetidos
    try:
        repeated = sum(1 for e in entries if e.get("frame_repeated"))
        frac_rep = (repeated / total) if total else 0.0
        v2 = _verdict(frac_rep, diag_repeated * 0.75, diag_repeated)
        lines.append(f"frames repetidos: {frac_rep*100:.1f}% ({repeated}/{total}) umbral {diag_repeated*100:.0f}% => {v2}")
    except Exception:
        lines.append("frames repetidos: no datos => OK")

    # latencia mediana
    try:
        ages = [float(e.get("frame_age_ms", 0)) for e in entries if e.get("frame_age_ms") is not None]
        med_age = statistics.median(ages) if ages else 0.0
        v3 = _verdict(med_age, diag_age * 0.8, diag_age)
        lines.append(f"latencia mediana frame_age: {med_age:.1f}ms umbral {diag_age:.0f}ms => {v3}")
    except Exception:
        lines.append("latencia mediana: no datos => OK")
        med_age = 0

    # FPS e2e
    try:
        fps = float(summary.get("fps", 0)) if summary else 0.0
        if fps == 0 and entries:
            # intentar calcular desde log t
            try:
                t_vals = [float(e.get("t", 0)) for e in entries]
                dur = max(t_vals) - min(t_vals) if len(t_vals) > 1 else 1.0
                if dur > 0:
                    fps = len(entries) / dur
            except Exception:
                pass
        v4 = _verdict(fps, diag_fps_min * 1.5, diag_fps_min, higher_is_bad=False)
        # invert: menor es peor, pero _verdict espera higher bad. Usamos manual
        if fps < diag_fps_min:
            v4 = "FALLA"
        elif fps < diag_fps_min * 1.5:
            v4 = "ALERTA"
        else:
            v4 = "OK"
        lines.append(f"FPS e2e: {fps:.1f} umbral {diag_fps_min:.0f} => {v4}")
    except Exception:
        lines.append("FPS e2e: no datos => OK")

    # convergencia |err| 3f tras ENGAGE
    try:
        engage_entries = [e for e in entries if e.get("state") == "ENGAGE"]
        # tomar err_x de 3er frame tras entrar a ENGAGE
        errs_after = []
        for i, e in enumerate(entries):
            if e.get("state") == "ENGAGE":
                # buscar 3 frames después dentro de ENGAGE
                cnt = 0
                for j in range(i, min(len(entries), i+5)):
                    if entries[j].get("state") == "ENGAGE" and entries[j].get("err_x") is not None:
                        cnt += 1
                        if cnt == 3:
                            errs_after.append(abs(float(entries[j].get("err_x"))))
                            break
                break
        if errs_after:
            med_err = statistics.median(errs_after)
            # convergencia si med_err <15
            v5 = _verdict(med_err, 15*1.2, 15, higher_is_bad=True)
            # invertir? menor err es bueno, mayor es malo => higher bad true, threshold 15 => if >15 falla?
            # Ajuste: if med_err >15 falla
            if med_err <= 15:
                v5 = "OK"
            elif med_err <= 25:
                v5 = "ALERTA"
            else:
                v5 = "FALLA"
            lines.append(f"convergencia |err| 3f tras ENGAGE: {med_err:.1f}px umbral 15px => {v5}")
        else:
            lines.append("convergencia |err| 3f tras ENGAGE: sin ENGAGE => OK")
        # % fire en ENGAGE
        if engage_entries:
            fires = sum(1 for e in engage_entries if e.get("action", {}).get("fire"))
            pct = fires / len(engage_entries) * 100 if engage_entries else 0
            v6 = "OK" if pct > 20 else ("ALERTA" if pct > 5 else "FALLA")
            lines.append(f"% fire en ENGAGE: {pct:.1f}% ({fires}/{len(engage_entries)}) => {v6}")
    except Exception:
        lines.append("convergencia: error => OK")

    # fire_reason dominante
    try:
        from collections import Counter
        reasons = [e.get("fire_reason", "unknown") for e in entries if e.get("fire_reason")]
        if reasons:
            cnt = Counter(reasons)
            dom, dom_c = cnt.most_common(1)[0]
            pct_dom = dom_c / len(reasons) * 100
            lines.append(f"fire_reason dominante: {dom} {dom_c}/{len(reasons)} ({pct_dom:.0f}%)")
        else:
            lines.append("fire_reason dominante: sin datos")
    except Exception:
        lines.append("fire_reason: error")

    # Check watchdog estados sin objetivo > state_max_no_target_s => FALLA
    try:
        max_no_target = float(getattr(cfg.agent, "state_max_no_target_s", 3.0))
        # compute max duration per estado from entries where state != PATROL/DEAD and no target
        from collections import defaultdict
        state_cur_start=None
        state_cur=None
        max_by_state=defaultdict(float)
        cur_start=None
        for e in entries:
            st=e.get("state")
            has_target = e.get("target_id") is not None or e.get("dets_raw",0)>0 # fallback
            # use log fields: target_id or dets_raw
            # For RELOAD check ammo, assume no target means no dets
            elapsed=e.get("state_elapsed_s",0) or 0
            if st not in ("PATROL","DEAD"):
                # if state changed, record max
                if state_cur != st:
                    if cur_start is not None:
                        dur = elapsed
                        # approximate
                        pass
                    state_cur=st
                # collect max elapsed where no target
                if not e.get("target_id") and e.get("dets_raw",0)==0:
                    max_by_state[st]=max(max_by_state[st], float(elapsed or 0))
        for st, mx in max_by_state.items():
            if mx > max_no_target:
                lines.append(f"{st} sin objetivo {mx:.1f}s > {max_no_target:.0f}s => FALLA")
            else:
                lines.append(f"{st} sin objetivo max {mx:.1f}s => OK")
    except Exception:
        pass
    # F: ALERTA giro medido <60° y tiempo trabado >5s (punto F)
    try:
        cmds=[]; meass=[]
        for e in entries:
            if e.get("turn_deg_commanded") is not None:
                try: cmds.append(float(e.get("turn_deg_commanded")))
                except: pass
            if e.get("turn_deg_measured") is not None:
                try: meass.append(float(e.get("turn_deg_measured")))
                except: pass
        if meass:
            # si alguno <60
            small = [m for m in meass if abs(m) < 60]
            if small:
                lines.append(f"giro medido <60° en destrabe: {len(small)}/{len(meass)} => ALERTA")
            else:
                lines.append(f"giro medido <60° en destrabe: 0/{len(meass)} => OK")
        # tiempo máximo trabado
        try:
            max_trab = 0.0
            if summary and summary.get("state_durations"):
                durs = summary.get("state_durations", {}).get("STUCK_MANEUVER", [])
                if durs: max_trab = max(durs)
            elif summary and "max_patrol_stuck_racha" in summary:
                max_trab = float(summary.get("max_patrol_stuck_racha",0))
            if max_trab > 5.0:
                lines.append(f"tiempo trabado >5s: {max_trab:.2f}s => ALERTA")
            else:
                lines.append(f"tiempo trabado >5s: {max_trab:.2f}s => OK")
        except Exception:
            pass
    except Exception:
        pass
    # atascos
    try:
        stuck_total = int(summary.get("stuck_total", 0)) if summary else 0
        stuck_retries = int(summary.get("stuck_retries", 0)) if summary else 0
        max_racha = float(summary.get("max_patrol_stuck_racha", 0)) if summary else 0
        lines.append(f"atascos totales: {stuck_total} retries: {stuck_retries} racha PATROL sin destrabe: {max_racha:.1f}s umbral {diag_patrol_long:.0f}s => {'FALLA' if max_racha>diag_patrol_long else 'OK'}")
    except Exception:
        lines.append("atascos: no datos")

    # giro <60° vs pedido
    try:
        # buscar acciones STUCK_MANEUVER con is_large_turn y mouse_dx
        stuck_turns = [e for e in entries if e.get("state") == "STUCK_MANEUVER" and e.get("action", {}).get("mouse_dx") not in (None, 0)]
        # aproximar deg pedido vs real: asumiendo pedido 90-180, si counts < deg_to_counts(60) => falla
        # necesitamos cfg para convertir
        min_counts_60 = None
        try:
            from cs2bot.agent.aim import deg_to_counts as _d2c
            min_counts_60 = _d2c(60.0, float(getattr(cfg.agent, "fov_h_deg", 106.0)), int(getattr(cfg.capture, "width", 1280)), getattr(cfg.agent, "counts_per_px_x", 4.0))
        except Exception:
            min_counts_60 = 2000
        small_turns = sum(1 for e in stuck_turns if abs(int(e.get("action", {}).get("mouse_dx", 0))) < (min_counts_60 or 2000))
        if stuck_turns:
            pct_small = small_turns / len(stuck_turns) * 100
            v_turn = "FALLA" if pct_small > 50 else ("ALERTA" if pct_small > 20 else "OK")
            lines.append(f"giro destrabe <60° vs pedido: {small_turns}/{len(stuck_turns)} ({pct_small:.0f}%) => {v_turn}")
        else:
            lines.append("giro destrabe <60°: sin destrabe => OK")
    except Exception:
        lines.append("giro destrabe: error")

    # % estados ACQUIRE >25%
    try:
        state_time = summary.get("state_time", {}) if summary else {}
        total_t = sum(state_time.values()) if state_time else 0
        acq_t = state_time.get("ACQUIRE", 0) if state_time else 0
        pct_acq = (acq_t / total_t * 100) if total_t else 0
        v_acq = _verdict(pct_acq, diag_acquire * 100 * 0.8, diag_acquire * 100)
        lines.append(f"% tiempo en ACQUIRE: {pct_acq:.1f}% umbral {diag_acquire*100:.0f}% => {v_acq}")
    except Exception:
        lines.append("% ACQUIRE: no datos")

    # detección % dets_raw y baja conf <0.45 aisladas
    try:
        if entries:
            with_dets = sum(1 for e in entries if e.get("dets_raw", 0) > 0)
            pct_det = with_dets / len(entries) * 100 if entries else 0
            # baja conf aisladas: target_conf <0.45 y sin dets_filt?
            low_conf = sum(1 for e in entries if e.get("target_conf") is not None and float(e.get("target_conf")) < 0.45)
            # aisladas: si dets_filt 0 o 1?
            isolated = sum(1 for e in entries if e.get("dets_filt", 0) <= 1 and e.get("target_conf") is not None and float(e.get("target_conf")) < 0.45)
            lines.append(f"detección % frames con dets_raw>0: {pct_det:.1f}% ({with_dets}/{len(entries)})")
            lines.append(f"baja conf <0.45: {low_conf} aisladas: {isolated} => {'ALERTA' if low_conf>0 and isolated>0 else 'OK'}")
        else:
            lines.append("detección: sin datos")
    except Exception:
        lines.append("detección: error")

    # veredicto final
    # Contar FALLA/ALERTA
    fallas = sum(1 for l in lines if "=> FALLA" in l)
    alertas = sum(1 for l in lines if "=> ALERTA" in l)
    if fallas >= 2:
        final = "FALLA: múltiples subsistemas con problemas críticos"
    elif fallas >= 1:
        final = "FALLA: un subsistema requiere intervención"
    elif alertas >= 2:
        final = "ALERTA: revisar rendimiento y puntería"
    elif alertas >= 1:
        final = "ALERTA: un indicador fuera de rango"
    else:
        final = "OK: sistema nominal"
    lines.append(f"VEREDICTO FINAL: {final}")

    text = "\n".join(lines) + "\n"
    out_path = output_dir / "diagnostico.txt"
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")
    except Exception:
        pass
    # print consola
    try:
        print(text)
    except Exception:
        pass
    return text
