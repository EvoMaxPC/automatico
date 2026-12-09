"""Lazo principal del agente (Bloque C)."""

from __future__ import annotations

import json
import logging
import random
import time
from pathlib import Path
from typing import Callable

import cv2  # type: ignore
import numpy as np

from cs2bot.config import AppConfig, PROJECT_ROOT
from cs2bot.agent.calibration import resolve_counts_per_px
from cs2bot.agent.capture_thread import CaptureThread
from cs2bot.agent.filters import apply_filters
from cs2bot.agent.tracker import Tracker
from cs2bot.agent.state import GSIStateManager
from cs2bot.agent.policy import Policy, Action
from cs2bot.agent.motion import MotionBuffer, frame_diff_metric
from cs2bot.agent.aim import BurstController
from cs2bot.vision.detector import Detection

logger = logging.getLogger(__name__)


def is_cs2_foreground(window_title: str, focus_check: Callable[[], bool] | None = None) -> bool:
    """Verifica si CS2 está al frente."""
    if focus_check is not None:
        try:
            return focus_check()
        except Exception:
            return False
    # fallback a controller logic (ctypes)
    if focus_check is None:
        try:
            from cs2bot.control.controller import _default_focus_check

            checker = _default_focus_check(window_title)
            return checker()
        except Exception:
            return True  # en Linux no podemos verificar, asumimos sí


def run_agent_loop(
    cfg: AppConfig,
    capture,  # ScreenCapture or fake
    detector,  # Detector
    controller,  # Controller or fake
    gsi_server,  # GSIServer or fake with latest()
    output_dir: Path,
    weights_path: Path | None = None,
    seconds: float = 120.0,
    dry_run: bool = False,
    no_fire: bool = False,
    conf_override: float | None = None,
    save_dir: Path | None = None,
    clock: Callable[[], float] = time.monotonic,
    rng: random.Random | None = None,
    focus_check: Callable[[], bool] | None = None,
    emergency=None,
) -> dict:
    """Lazo principal. Retorna resumen. Testeable con fakes."""
    rng = rng or random.Random(0)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "log.jsonl"
    log_file = open(log_path, "w", encoding="utf-8")

    # resolver calibración
    cpx, cpy = resolve_counts_per_px(cfg.agent)
    if (cpx is None or cpy is None) and not dry_run:
        # intentar de nuevo con calibración file
        raise RuntimeError(
            "Falta calibración: counts_per_px_x/y es null y no hay runs/calibration.json. "
            "Ejecutá: python -m cs2bot.main agent-calibrate"
        )
    # si hay override, crear cfg efectiva
    effective_cfg = cfg.agent
    if conf_override is not None:
        effective_cfg = effective_cfg.model_copy(update={"conf_acquire": conf_override, "conf_keep": min(conf_override, effective_cfg.conf_keep)})

    # si hay calibración, inyectar en cfg efectiva
    if cpx is not None and cpy is not None:
        effective_cfg = effective_cfg.model_copy(update={"counts_per_px_x": cpx, "counts_per_px_y": cpy})

    # Tracker y policy
    tracker = Tracker(
        conf_acquire=effective_cfg.conf_acquire,
        conf_keep=effective_cfg.conf_keep,
        confirm_frames=effective_cfg.confirm_frames,
        lost_frames=effective_cfg.lost_frames,
        iou_thresh=0.3,
        clock=clock,
    )
    gsi_mgr = GSIStateManager(stale_after_s=15.0, clock=clock)
    # pasar ancho captura para conversión deg->counts (FOV)
    try:
        cap_w = int(cfg.capture.width)
    except Exception:
        cap_w = 1280
    policy = Policy(effective_cfg, cfg.keys, rng=rng, clock=clock, capture_width=cap_w)
    burst = BurstController(
        burst_max=effective_cfg.burst_max,
        shot_interval_ms=effective_cfg.shot_interval_ms,
        burst_pause_ms=effective_cfg.burst_pause_ms,
        clock=clock,
    )

    # métricas
    start_t = clock()
    last_frame_id = -1
    frame_count = 0
    state_time: dict[str, float] = {}
    state_last_enter = start_t
    last_state = policy.state.value
    state_episodes: dict[str, int] = {last_state: 1}
    state_durations: dict[str, list[float]] = {}
    shots = 0
    bursts = 0
    stuck_events = 0
    stuck_by_time = 0
    stuck_by_motion = 0
    paused_count = 0
    paused_time = 0.0
    paused_start: float | None = None
    dead_time = 0.0
    dead_start: float | None = None
    e2e_times: list[float] = []
    prev_frame = None
    diff_history: list[float] = []
    motion_buffer = MotionBuffer(delay_s=0.3, clock=clock)
    max_patrol_stuck_racha = 0.0
    patrol_low_start: float | None = None
    metrics_state: dict = {}
    fire_reason_counts: dict[str, int] = {}
    # save-dir manejo
    saved_engage = 0
    saved_patrol = 0
    last_save_t = 0.0

    # capture thread
    cap_thread = CaptureThread(capture, clock=clock)
    cap_thread.start()

    # para tracking de teclas presionadas (para release_all en excepción)
    pressed_keys: set[str] = set()

    def apply_action(action):
        nonlocal pressed_keys, shots, bursts
        if dry_run:
            return
        # si no hay calibración y no dry_run, no mandar mouse (ya validado arriba, pero por si acaso)
        # manejar teclas de movimiento: forward etc
        # mapeo Action -> KeysConfig
        key_map = {
            "forward": cfg.keys.forward,
            "back": cfg.keys.back,
            "left": cfg.keys.left,
            "right": cfg.keys.right,
            "jump": cfg.keys.jump,
            "crouch": cfg.keys.crouch,
        }
        # determinar qué teclas deberían estar presionadas
        desired = set()
        if action.forward:
            desired.add("forward")
        if action.backward:
            desired.add("back")
        if action.left:
            desired.add("left")
        if action.right:
            desired.add("right")
        if action.crouch:
            desired.add("crouch")
        # manejar press/release
        for k in list(desired):
            if k not in pressed_keys:
                try:
                    controller.key_down(key_map[k])
                    pressed_keys.add(k)
                except Exception:
                    pass
        for k in list(pressed_keys):
            if k not in desired:
                try:
                    controller.key_up(key_map[k])
                    pressed_keys.discard(k)
                except Exception:
                    pass
        # reload
        if action.reload:
            try:
                controller.tap(cfg.keys.reload, 0.05)
            except Exception:
                pass
        # jump
        if action.jump:
            try:
                controller.tap(cfg.keys.jump, 0.05)
            except Exception:
                pass
        # mouse: manejo de giro grande por sub-pasos (independiente de FPS y sin recorte max_step_counts)
        if getattr(action, "is_large_turn", False) and (action.mouse_dx != 0 or action.mouse_dy != 0):
            total_dx = int(action.mouse_dx)
            total_dy = int(action.mouse_dy)
            # si hay dy, tratar similar (aunque normalmente solo yaw)
            # por ahora solo manejamos dx, dy se aplica igual por sub-pasos si es grande
            try:
                step_max = int(getattr(effective_cfg, "stuck_turn_step_counts", 60))
            except Exception:
                step_max = 60
            try:
                delay_s = float(getattr(effective_cfg, "stuck_turn_step_delay_ms", 10)) / 1000.0
            except Exception:
                delay_s = 0.01

            def _abort_check():
                # emergencia
                if emergency and getattr(emergency, "triggered", False):
                    return True
                # foco
                try:
                    if not is_cs2_foreground(cfg.game.window_title, focus_check):
                        return True
                except Exception:
                    pass
                return False

            # helper para ejecutar un eje
            def _do_axis(total):
                if total == 0:
                    return
                sign = 1 if total > 0 else -1
                remaining = abs(total)
                while remaining > 0:
                    if _abort_check():
                        # abortar giro, liberar y salir
                        try:
                            release_all()
                        except Exception:
                            pass
                        break
                    chunk = min(step_max, remaining)
                    chunk = chunk * sign
                    try:
                        if total_dx != 0:
                            controller.mouse_move(chunk, 0)
                        else:
                            controller.mouse_move(0, chunk)
                    except Exception:
                        # si falla por foco/emergencia, abortar
                        if _abort_check():
                            break
                    remaining -= abs(chunk)
                    # esperar con chequeo de emergencia
                    if delay_s > 0:
                        try:
                            if emergency and hasattr(emergency, "wait"):
                                # esperar interrumpible
                                if emergency.wait(timeout=delay_s):
                                    break
                                # también chequear foco tras espera
                                if _abort_check():
                                    break
                            else:
                                time.sleep(delay_s)
                                if _abort_check():
                                    break
                        except Exception:
                            time.sleep(delay_s)

            # ejecutar dx y dy (normalmente solo dx)
            if total_dx != 0:
                _do_axis(total_dx)
            if total_dy != 0:
                _do_axis(total_dy)
        elif action.mouse_dx != 0 or action.mouse_dy != 0:
            # clamp ya hecho en policy, pero controller también hace clamp
            try:
                controller.mouse_move(action.mouse_dx, action.mouse_dy)
            except Exception:
                pass
        # fire con diagnóstico fino
        # no_fire flag externo (args) -> no disparar
        if getattr(action, "fire", False) and no_fire:
            try:
                object.__setattr__(action, "fire_reason", "no_fire_flag")
            except Exception:
                pass
            # liberar para que no dispare
            try:
                action.fire = False  # type: ignore
            except Exception:
                try:
                    object.__setattr__(action, "fire", False)
                except Exception:
                    pass
        if getattr(action, "fire", False):
            # burst controller
            can = burst.can_fire(clock())
            if not can:
                try:
                    br = burst.block_reason(clock()) if hasattr(burst, "block_reason") else None
                except Exception:
                    br = None
                if br == "burst_pause":
                    try:
                        object.__setattr__(action, "fire_reason", "burst_pause")
                    except Exception:
                        pass
                else:
                    try:
                        object.__setattr__(action, "fire_reason", "shot_interval")
                    except Exception:
                        pass
                try:
                    object.__setattr__(action, "fire", False)
                except Exception:
                    pass
            else:
                # asegurar fire_reason = fire
                try:
                    object.__setattr__(action, "fire_reason", "fire")
                except Exception:
                    pass
                try:
                    controller.click("left", 0.05)
                    burst.notify_shot(clock())
                    shots += 1
                    if burst.shots_in_burst == 0 and burst.burst_pause_until is not None:
                        bursts += 1
                except Exception:
                    pass
        else:
            # no fire: asegurar fire_reason no vacío para diagnóstico; si policy no seteó, inferir
            if getattr(action, "fire_reason", None) is None:
                # puede ser reloading etc ya seteado, sino no_target por defecto
                try:
                    object.__setattr__(action, "fire_reason", "no_target")
                except Exception:
                    pass

    def release_all():
        for k in list(pressed_keys):
            try:
                controller.key_up(cfg.keys.__dict__.get(k, k))
            except Exception:
                pass
        pressed_keys.clear()
        try:
            controller.release_all()
        except Exception:
            pass

    # loop principal
    try:
        while True:
            now = clock()
            if seconds > 0 and (now - start_t) >= seconds:
                break
            if emergency and getattr(emergency, "triggered", False):
                logger.info("Emergencia F10")
                break

            # foco check
            is_foreground = True
            if focus_check is not None or cfg.game.window_title:
                try:
                    is_foreground = is_cs2_foreground(cfg.game.window_title, focus_check)
                except Exception:
                    is_foreground = True
            if not is_foreground:
                if paused_start is None:
                    paused_start = now
                    paused_count += 1
                    release_all()
                    logger.info("Pausado: CS2 no al frente")
                # no enviar entrada, soltar todo
                time.sleep(0.05)
                continue
            else:
                if paused_start is not None:
                    paused_time += now - paused_start
                    paused_start = None
                    logger.info("Retomando: CS2 al frente")

            latest = cap_thread.get_latest()
            if latest is None:
                time.sleep(0.005)
                continue
            frame, frame_t, fid = latest
            if fid == last_frame_id:
                time.sleep(0.005)
                continue
            last_frame_id = fid
            t0 = clock()

            # actualizar GSI
            try:
                gs = gsi_server.latest() if gsi_server else None
                if gs:
                    gsi_mgr.update(gs)
            except Exception:
                pass
            agent_state = gsi_mgr.get()

            # detector
            t_inf_start = clock()
            try:
                dets_raw: list[Detection] = detector.predict(frame)
            except Exception as e:
                logger.error(f"Detector error: {e}")
                dets_raw = []
            t_inf_end = clock()

            # filtrado
            fw = cfg.capture.width
            fh = cfg.capture.height
            # usar conf_keep para filtrado? spec dice conf_acquire / conf_keep, pero filtros usan umbral
            # Usamos conf_keep como umbral mínimo para filtrado previo (más permisivo)
            dets_filt = apply_filters(
                dets_raw,
                fw,
                fh,
                effective_cfg.conf_keep,
                effective_cfg.ignore_zones,
                effective_cfg.nms_iou,
                effective_cfg.contain_iomin,
            )

            # tracker
            tracker.update(dets_filt)
            confirmed = tracker.confirmed_tracks
            unconfirmed = [t for t in tracker.tracks if not t.confirmed]
            target = tracker.select_target(effective_cfg.crosshair_xy, effective_cfg.aim_height_frac)

            # motion diff con MotionBuffer 0.3s + ignore_zones (corrige pared)
            motion_score: float | None = None
            try:
                frame_bgr = frame  # CaptureThread guarda frame BGR directo
                # si es tupla, ya es frame
                motion_buffer.push(frame_bgr, frame_t)
                delayed = motion_buffer.get_delayed(now)
                if delayed is not None:
                    ignore_z = getattr(effective_cfg, "ignore_zones", None)
                    motion_score = frame_diff_metric(delayed, frame_bgr, frame_w=fw, frame_h=fh, ignore_zones=ignore_z)
                    diff_history.append(motion_score)
                    if len(diff_history) > 100:
                        diff_history = diff_history[-100:]
                    # métricas para log/resumen
                    try:
                        stuck_thresh = getattr(effective_cfg, "stuck_motion_thresh", effective_cfg.patrol.stuck_diff_threshold)
                    except Exception:
                        stuck_thresh = 2.5
                    try:
                        stuck_time = getattr(effective_cfg, "stuck_time_s", 1.5)
                    except Exception:
                        stuck_time = 1.5
                    # acumulación bajo umbral al final de historia
                    low_start = None
                    for i in range(len(diff_history) - 1, -1, -1):
                        if diff_history[i] < stuck_thresh:
                            continue
                        else:
                            low_start = i + 1
                            break
                    if low_start is None:
                        low_start = 0
                    low_count = len(diff_history) - low_start
                    stuck_accum_s = 0.0
                    stuck_candidate = False
                    if low_count > 0 and all(v < stuck_thresh for v in diff_history[low_start:]):
                        # estimar tiempo según intervalo medio (usar frame_interval de captura o clock)
                        # fallback 1/30 si no hay datos
                        est_interval = 0.033
                        try:
                            if len(e2e_times) > 0:
                                est_interval = sum(e2e_times[-10:]) / len(e2e_times[-10:]) / 1000.0
                                if est_interval <= 0:
                                    est_interval = 0.05
                        except Exception:
                            pass
                        stuck_accum_s = round(low_count * est_interval, 2)
                        stuck_candidate = stuck_accum_s >= 0.8 * stuck_time
                    metrics_state["motion_score"] = round(float(motion_score), 2) if motion_score is not None else None
                    metrics_state["stuck_candidate"] = stuck_candidate
                    metrics_state["stuck_accum_s"] = stuck_accum_s
                    # máx racha PATROL forward sin giro con motion bajo
                    try:
                        is_patrol = getattr(policy, "state", None) and policy.state.value == "PATROL"
                        last_fwd = getattr(policy, "_last_action_forward", True)
                        last_dx = abs(getattr(policy, "_last_action_mouse_dx", 0))
                        if is_patrol and last_fwd and last_dx <= 5 and motion_score is not None and motion_score < stuck_thresh:
                            if patrol_low_start is None:
                                patrol_low_start = now
                            racha = now - patrol_low_start
                            if racha > max_patrol_stuck_racha:
                                max_patrol_stuck_racha = racha
                        else:
                            patrol_low_start = None
                    except Exception:
                        pass
                else:
                    # aún sin delayed, no hay métrica
                    pass
            except Exception as exc:
                logger.debug(f"motion error: {exc}")
            prev_frame = frame.copy() if hasattr(frame, "copy") else frame

            # policy con motion_score
            try:
                action = policy.update(agent_state, confirmed, unconfirmed, target, frame_t, diff_history=diff_history, motion_score=motion_score, motion_time_s=metrics_state.get("stuck_accum_s"))
            except Exception as e:
                logger.error(f"Policy error: {e}")
                action = Action(state=policy.state.value)

            # verificar si estado cambió para métricas de tiempo y episodios
            if action.state != last_state:
                # acumular tiempo en estado anterior
                dur = now - state_last_enter
                state_time[last_state] = state_time.get(last_state, 0.0) + dur
                state_durations.setdefault(last_state, []).append(dur)
                # nuevo episodio para el nuevo estado
                state_episodes[action.state] = state_episodes.get(action.state, 0) + 1
                last_state = action.state
                state_last_enter = now
                if action.state == "STUCK_MANEUVER":
                    stuck_events += 1
                    # distinguir por policy contadores o stuck_reason
                    reason = getattr(action, "stuck_reason", None)
                    if reason == "time":
                        stuck_by_time += 1
                    elif reason == "motion":
                        stuck_by_motion += 1
                    else:
                        # fallback: inferir por diferencia entre contadores policy
                        try:
                            # policy lleva contadores totales
                            if getattr(policy, "stuck_by_time", 0) > stuck_by_time:
                                stuck_by_time = policy.stuck_by_time
                            if getattr(policy, "stuck_by_motion", 0) > stuck_by_motion:
                                stuck_by_motion = policy.stuck_by_motion
                        except Exception:
                            pass
            # dead time track
            if not agent_state.alive:
                if dead_start is None:
                    dead_start = now
            else:
                if dead_start is not None:
                    dead_time += now - dead_start
                    dead_start = None

            # ejecutar acción (incluye burst)
            apply_action(action)

            # latencia e2e
            t1 = clock()
            e2e_times.append((t1 - t0) * 1000.0)

            # log
            # error_px para log: si hay target
            err_x = err_y = None
            if target:
                from cs2bot.agent.aim import aim_point

                ax, ay = aim_point(target.det, effective_cfg.aim_height_frac)
                err_x = ax - effective_cfg.crosshair_xy[0]
                err_y = ay - effective_cfg.crosshair_xy[1]
            # campos nuevos: conf y tamaño del blanco y mejor detección filtrada
            target_conf = target.det.conf if target else None
            target_w = target.det.width if target else None
            target_h = target.det.height if target else None
            best_det = max(dets_filt, key=lambda d: d.conf) if dets_filt else None
            best_det_conf = best_det.conf if best_det else None
            best_det_w = best_det.width if best_det else None
            best_det_h = best_det.height if best_det else None

            # fire_reason para diagnóstico
            fire_reason_log = getattr(action, "fire_reason", None)
            if fire_reason_log is None:
                # fallback: si no seteado, inferir
                if getattr(action, "fire", False):
                    fire_reason_log = "fire"
                else:
                    fire_reason_log = "no_target"
            weapon_log = getattr(agent_state, "weapon", None) or getattr(agent_state, "weapon_name", None)
            # contar por motivo
            try:
                fire_reason_counts[fire_reason_log] = fire_reason_counts.get(fire_reason_log, 0) + 1
            except Exception:
                pass
            log_entry = {
                "t": round(now - start_t, 3),
                "state": action.state,
                "dets_raw": len(dets_raw),
                "dets_filt": len(dets_filt),
                "motion_score": metrics_state.get("motion_score"),
                "stuck_candidate": metrics_state.get("stuck_candidate", False),
                "stuck_accum_s": metrics_state.get("stuck_accum_s", 0.0),
                "target_id": target.id if target else None,
                "err_x": err_x,
                "err_y": err_y,
                "target_conf": target_conf,
                "target_w": target_w,
                "target_h": target_h,
                "best_det_conf": best_det_conf,
                "best_det_w": best_det_w,
                "best_det_h": best_det_h,
                "action": {
                    "forward": action.forward,
                    "mouse_dx": action.mouse_dx,
                    "mouse_dy": action.mouse_dy,
                    "fire": action.fire,
                    "reload": action.reload,
                },
                "fire_reason": fire_reason_log,
                "latency_inf_ms": round((t_inf_end - t_inf_start) * 1000.0, 2),
                "latency_e2e_ms": round((t1 - t0) * 1000.0, 2),
                "alive": agent_state.alive,
                "ammo_clip": agent_state.ammo_clip,
                "weapon": weapon_log,
            }
            try:
                log_file.write(json.dumps(log_entry) + "\n")
            except Exception:
                pass

            # save-dir: guardar hasta 40 ENGAGE y 10 PATROL
            if save_dir is not None:
                save_dir.mkdir(parents=True, exist_ok=True)
                should_save = False
                if action.state == "ENGAGE" and saved_engage < 40:
                    # throttling 0.5s?
                    if now - last_save_t >= 0.5:
                        should_save = True
                        saved_engage += 1
                elif action.state == "PATROL" and saved_patrol < 10:
                    if now - last_save_t >= 1.0:
                        should_save = True
                        saved_patrol += 1
                if should_save:
                    try:
                        # anotar frame
                        vis = frame.copy()
                        for d in dets_filt:
                            color = (0, 255, 0) if (target and d == target.det) else (255, 0, 0)
                            cv2.rectangle(vis, (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2)), color, 2)
                            cv2.putText(vis, f"{d.name} {d.conf:.2f}", (int(d.x1), max(10, int(d.y1) - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                        # crosshair
                        cx, cy = effective_cfg.crosshair_xy
                        cv2.drawMarker(vis, (cx, cy), (0, 0, 255), markerType=cv2.MARKER_CROSS, markerSize=10, thickness=1)
                        sec = int(now - start_t)
                        # nombre incluye estado y dets
                        fname = f"t{sec:03d}s_{action.state}_{len(dets_filt)}det.jpg"
                        out_path = save_dir / fname
                        # manejar colisión
                        if out_path.exists():
                            out_path = save_dir / f"{out_path.stem}_{frame_count}.jpg"
                        cv2.imwrite(str(out_path), vis)
                        last_save_t = now
                    except Exception:
                        pass

            frame_count += 1

            # pequeña pausa para no saturar
            # si emergency trigger, break
            if emergency and getattr(emergency, "triggered", False):
                break

    finally:
        # acumular último estado
        try:
            now = clock()
            dur = now - state_last_enter
            state_time[last_state] = state_time.get(last_state, 0.0) + dur
            state_durations.setdefault(last_state, []).append(dur)
            if dead_start is not None:
                dead_time += now - dead_start
            if paused_start is not None:
                paused_time += now - paused_start
        except Exception:
            pass
        # liberar
        try:
            release_all()
        except Exception:
            pass
        try:
            cap_thread.stop()
        except Exception:
            pass
        try:
            log_file.close()
        except Exception:
            pass

    # resumen
    total_frames = frame_count
    fps_e2e = total_frames / (clock() - start_t) if (clock() - start_t) > 0 else 0
    try:
        acquire_timeouts = getattr(policy, "acquire_timeouts", 0)
    except Exception:
        acquire_timeouts = 0
    resumen_path = output_dir / "resumen.txt"
    lines = [
        f"Frames totales: {total_frames}",
        f"FPS e2e: {fps_e2e:.1f}",
        f"Segundos por estado:",
    ]
    for st, tm in state_time.items():
        ep = state_episodes.get(st, 1 if tm > 0 else 0)
        durs = state_durations.get(st, [])
        if durs:
            avg = sum(durs) / len(durs) if durs else 0
            mx = max(durs) if durs else 0
            lines.append(f"  {st}: {tm:.1f}s (episodios: {ep}, media: {avg:.2f}s, max: {mx:.2f}s)")
        else:
            lines.append(f"  {st}: {tm:.1f}s (episodios: {ep})")
    lines.append(f"Acquire timeouts: {acquire_timeouts}")
    lines.append(f"Disparos: {shots}")
    lines.append(f"Ráfagas: {bursts}")
    lines.append(f"Atascos: {stuck_events}")
    try:
        lines.append(f"stuck_total: {stuck_events}")
    except Exception:
        pass
    try:
        lines.append(f"stuck_by_time: {stuck_by_time}")
    except Exception:
        pass
    try:
        lines.append(f"stuck_by_motion: {stuck_by_motion}")
    except Exception:
        pass
    try:
        stuck_maneuver_s = state_time.get("STUCK_MANEUVER", 0.0)
        lines.append(f"stuck_maneuver_s: {stuck_maneuver_s:.2f}")
    except Exception:
        pass
    # compat alias
    try:
        lines.append(f"atascos_por_tiempo: {stuck_by_time}")
    except Exception:
        pass
    try:
        lines.append(f"max_racha_PATROL_forward_motion_bajo_umbral_s: {max_patrol_stuck_racha:.2f}")
    except Exception:
        pass
    # diagnóstico fuego: conteo por fire_reason
    try:
        # asegurar todas las claves esperadas en el resumen aunque 0
        all_reasons = ["fire","out_of_tolerance","ammo_empty","ammo_unknown","shot_interval","burst_pause","reloading","no_target","no_fire_flag"]
        parts = []
        for r in all_reasons:
            c = fire_reason_counts.get(r, 0)
            parts.append(f"{r}={c}")
        # incluir también otras razones inesperadas
        for k, v in fire_reason_counts.items():
            if k not in all_reasons:
                parts.append(f"{k}={v}")
        lines.append("fire_reason_counts: " + ", ".join(parts))
        # también log detallado individual
        for r in all_reasons:
            if fire_reason_counts.get(r, 0) > 0 or r in ("fire","out_of_tolerance"):
                lines.append(f"  fire_reason {r}: {fire_reason_counts.get(r,0)}")
    except Exception:
        pass
    lines.append(f"Pausas por ventana: {paused_count} ({paused_time:.1f}s)")
    lines.append(f"Tiempo en DEAD: {dead_time:.1f}s")
    lines.append(f"Frames guardados ENGAGE: {saved_engage}/40 PATROL: {saved_patrol}/10")
    try:
        resumen_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    except Exception:
        pass
    # imprimir
    for l in lines:
        print(l)

    return {
        "frames": total_frames,
        "fps": fps_e2e,
        "state_time": state_time,
        "state_episodes": state_episodes,
        "state_durations": state_durations,
        "acquire_timeouts": acquire_timeouts,
        "shots": shots,
        "bursts": bursts,
        "stuck": stuck_events,
        "stuck_total": stuck_events,
        "stuck_by_time": stuck_by_time,
        "stuck_by_motion": stuck_by_motion,
        "stuck_maneuver_s": state_time.get("STUCK_MANEUVER", 0.0),
        "paused": paused_count,
        "paused_time": paused_time,
        "dead_time": dead_time,
        "max_patrol_stuck_racha": max_patrol_stuck_racha,
        "e2e_times": e2e_times,
        "fire_reason_counts": fire_reason_counts,
    }
