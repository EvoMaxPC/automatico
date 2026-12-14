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
import hashlib
import math
import statistics

def _frame_hash_small(frame: np.ndarray) -> str:
    """Hash corto de imagen reducida 32x18 gris (para detectar frame repetido)."""
    try:
        small = cv2.resize(frame, (32, 18), interpolation=cv2.INTER_AREA)
        if len(small.shape) == 3:
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        else:
            gray = small
        # md5 8 chars
        return hashlib.md5(gray.tobytes()).hexdigest()[:8]
    except Exception:
        return "00000000"

logger = logging.getLogger(__name__)

class PerceptionGuardError(RuntimeError):
    """Error de guardia de percepción: no llegan lecturas getpos en guard_timeout_s."""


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
    save_raw_dir: Path | None = None,
    clock: Callable[[], float] = time.monotonic,
    rng: random.Random | None = None,
    focus_check: Callable[[], bool] | None = None,
    emergency=None,
    getpos_reader=None,
    getpos_tracker=None,
    sleep: Callable[[float], None] = time.sleep,
) -> dict:
    """Lazo principal. Retorna resumen. Testeable con fakes."""
    rng = rng or random.Random(0)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "log.jsonl"
    log_file = open(log_path, "w", encoding="utf-8")

    # resolver calibración - atrapar y soltar teclas antes de abortar
    cpx, cpy = resolve_counts_per_px(cfg.agent)
    if (cpx is None or cpy is None) and not dry_run:
        try:
            controller.release_all()
        except Exception:
            pass
        raise RuntimeError(
            "Falta calibración: counts_per_px_x/y es null y no hay runs/calibration.json. "
            "Ejecutá: python -m cs2bot.main agent-calibrate"
        )
    # showpos: inyectar ROI a ignore_zones y preparar lector (respaldo, deshabilitado por defecto)
    effective_cfg = cfg.agent
    showpos_reader = None
    showpos_tracker = None
    showpos_next_t = 0.0
    try:
        if getattr(cfg, "showpos", None) and getattr(cfg.showpos, "enabled", False):
            roi = getattr(cfg.showpos, "roi", None)
            if roi and len(roi) == 4:
                iz = list(effective_cfg.ignore_zones) if effective_cfg.ignore_zones else []
                if list(roi) not in [list(z) for z in iz]:
                    iz.append(list(roi))
                    effective_cfg = effective_cfg.model_copy(update={"ignore_zones": iz})
            try:
                from pathlib import Path as _P
                from cs2bot.vision.showpos import ShowposReader, ShowposTracker
                tpl_p = _P(cfg.showpos.template_path) if getattr(cfg.showpos, "template_path", None) else _P("models/showpos_glyphs.npz")
                if not tpl_p.is_absolute():
                    tpl_p = PROJECT_ROOT / tpl_p
                if tpl_p.exists():
                    showpos_reader = ShowposReader(template_path=tpl_p, char_step=getattr(cfg.showpos, "char_step", None), pitch_thresh=getattr(cfg.showpos, "pitch_score_thresh", 0.80), score_thresh=getattr(cfg.showpos, "score_thresh", 0.80))
                    showpos_tracker = ShowposTracker(jump_thresh=400.0, max_speed=getattr(cfg.showpos, "max_jump_speed", 300.0), jump_margin=getattr(cfg.showpos, "jump_margin", 100.0))
            except Exception:
                pass
    except Exception:
        pass
    # getpos: fuente principal via console.log — inyección testeable
    _injected_reader = getpos_reader
    _injected_tracker = getpos_tracker
    _use_injected = (_injected_reader is not None) or (_injected_tracker is not None)
    if not _use_injected:
        getpos_reader = None
        getpos_tracker = None
        getpos_next_press = 0.0
        getpos_next_poll = 0.0
        getpos_diagnostics: list[dict] = []
        try:
            if getattr(cfg, "getpos", None) and getattr(cfg.getpos, "enabled", True):
                from pathlib import Path as _P2
                from cs2bot.vision.getpos import GetposReader, GetposTracker, resolve_getpos_log_path
                log_path_cfg = getattr(cfg.getpos, "log_path", "") or ""
                if log_path_cfg:
                    gp_path = _P2(log_path_cfg)
                else:
                    try:
                        gp_path = resolve_getpos_log_path("")
                    except Exception as e:
                        logger.warning(f"getpos autodetect falló: {e}")
                        gp_path = None
                if gp_path is not None:
                    getpos_reader = GetposReader(log_path=gp_path, clock=clock)
                    getpos_tracker = GetposTracker(max_speed=getattr(cfg.getpos, "max_speed", 350.0), max_age_s=getattr(cfg.getpos, "max_age_s", 2.0))
        except Exception as e:
            logger.warning(f"getpos init falló: {e}")
    else:
        getpos_reader = _injected_reader
        getpos_tracker = _injected_tracker
        getpos_next_press = 0.0
        getpos_next_poll = 0.0
        getpos_diagnostics: list[dict] = []
    if conf_override is not None:
        effective_cfg = effective_cfg.model_copy(update={"conf_acquire": conf_override, "conf_keep": min(conf_override, effective_cfg.conf_keep)})

    # si hay calibración, inyectar en cfg efectiva
    if cpx is not None and cpy is not None:
        effective_cfg = effective_cfg.model_copy(update={"counts_per_px_x": cpx, "counts_per_px_y": cpy})
    # actualizar save_raw params con effective_cfg real
    try:
        save_raw_interval = float(getattr(effective_cfg, 'save_raw_interval_s', 0.7))
        save_raw_max = int(getattr(effective_cfg, 'save_raw_max', 400))
        save_raw_enabled = bool(getattr(effective_cfg, 'save_raw_enabled', True))
    except Exception:
        save_raw_interval=0.7; save_raw_max=400; save_raw_enabled=True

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
    # nav init (ETAPA B)
    nav_mesh = None
    nav_router = None
    nav_policy = None
    nav_locomotion = None
    nav_current_path = None
    nav_current_goal = None
    nav_visited_set: set[int] = set()
    nav_blocked_set: set[tuple[int,int]] = set()
    nav_replans = 0
    nav_max_without_goal = 0.0
    nav_without_goal_start: float | None = None
    nav_heading_samples: list[float] = []
    # P1 diagnósticos nav
    nav_diag_area: int | None = None
    nav_diag_goal_area: int | None = None
    nav_diag_goal_x: float | None = None
    nav_diag_goal_y: float | None = None
    nav_diag_path_len: int | None = None
    nav_diag_wp_idx: int | None = None
    nav_diag_wp_x: float | None = None
    nav_diag_wp_y: float | None = None
    nav_diag_phase: str = "idle"
    nav_diag_heading_err: float | None = None
    nav_diag_cmd_forward: bool = False
    nav_diag_cmd_dx: int = 0
    nav_diag_event: str | None = None
    nav_phase_time: dict[str, float] = {}
    nav_phase_last: str | None = None
    nav_phase_start: float = 0.0
    nav_event_counts: dict[str, int] = {}
    nav_max_stopped_with_goal: float = 0.0
    nav_stopped_with_goal_start: float | None = None
    nav_last_distinct_pos: tuple[float,float] | None = None
    nav_last_distinct_time: float | None = None
    nav_distinct_positions: list[tuple[float,float,float]] = []  # for velocity calc
    try:
        from pathlib import Path as _Pnav2
        from cs2bot.nav.navmesh import load_navmesh
        from cs2bot.nav.router import NavRouter
        from cs2bot.nav.policy import NavGoalPolicy
        from cs2bot.nav.locomotion import Locomotion
        mesh_path_cfg = getattr(getattr(cfg, 'nav', None), 'mesh_path', 'data/nav/de_dust2.nav')
        mesh_path = _Pnav2(mesh_path_cfg)
        if not mesh_path.is_absolute():
            cand2 = PROJECT_ROOT / mesh_path
            if cand2.exists():
                mesh_path = cand2
        if mesh_path.exists():
            eye2 = float(getattr(getattr(cfg, 'nav', None), 'eye_height_u', 58.0))
            nav_mesh = load_navmesh(mesh_path, eye_height_u=eye2)
            nav_router = NavRouter(nav_mesh)
            nav_policy = NavGoalPolicy(nav_mesh, nav_router, config=cfg, rng=rng)
            nav_policy.reset_blocked()
            nav_locomotion = Locomotion(controller, cfg, mesh=nav_mesh)
        else:
            logger.info(f"Nav mesh no encontrado en {mesh_path}, patrol sin navmesh")
    except Exception as e:
        logger.debug(f"Nav init falló: {e}")
        nav_mesh = None

    # métricas
    start_t = clock()
    # actualizar nav_phase_start ahora que start_t existe
    try:
        nav_phase_start = start_t
    except: pass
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
    aim_reason_counts: dict[str, int] = {}
    frame_age_values: list[float] = []
    frame_repeated_total: int = 0
    prev_frame_hash: str | None = None
    stuck_window_history: list[tuple[float, float]] = []  # (now, motion_score)
    stuck_retries_total: int = 0
    # para comparar escena antes/después de destrabe
    pre_stuck_hash: str | None = None
    pre_stuck_motion: float | None = None
    # save-dir manejo
    saved_engage = 0
    saved_patrol = 0
    last_save_t = 0.0
    # save-raw
    save_raw_count = 0
    last_save_raw_t = 0.0
    save_raw_interval = float(getattr(effective_cfg if 'effective_cfg' in locals() else cfg.agent, 'save_raw_interval_s', 0.7))
    save_raw_max = int(getattr(effective_cfg if 'effective_cfg' in locals() else cfg.agent, 'save_raw_max', 400))
    save_raw_enabled = bool(getattr(effective_cfg if 'effective_cfg' in locals() else cfg.agent, 'save_raw_enabled', True))
    # re-evaluar con cfg real después de effective_cfg definido? se ajustará luego si necesario

    # guardia de percepción: esperar guard_timeout_s a 1 lectura válida
    total_ticks_pos = 0
    pos_valid_true_ticks = 0
    seconds_without_pos = 0.0
    pos_invalid_since: float | None = None
    last_tick_time = start_t
    if not dry_run and getpos_reader is not None and getpos_tracker is not None and getattr(getattr(cfg, 'getpos', None), 'enabled', True):
        guard_start = clock()
        guard_next_press = guard_start
        press_hz = float(getattr(cfg.getpos, 'press_hz', 5.0))
        guard_timeout = float(getattr(cfg.getpos, 'guard_timeout_s', 6.0))
        guard_got = False
        while True:
            now_g = clock()
            if now_g - guard_start >= guard_timeout:
                break
            if now_g >= guard_next_press:
                try:
                    controller.press_getpos(press_key=getattr(cfg.getpos, "press_key", "f6"))
                except Exception:
                    pass
                guard_next_press = now_g + (1.0/press_hz if press_hz>0 else 0.2)
            try:
                r = getpos_reader.read()
                if r is not None:
                    st = getpos_tracker.update(r, now_g)
                    if st.pos_valid:
                        guard_got = True
                        break
                else:
                    st = getpos_tracker.update(None, now_g)
                    if st.pos_valid:
                        guard_got = True
                        break
            except Exception:
                pass
            try:
                sleep(0.02)
            except Exception:
                pass
        if not guard_got:
            msg = "No llegan lecturas de getpos. En la consola del juego ejecutá: exec cs2bot_match. Verificá con: bind f6 (debe responder getpos)."
            try:
                output_dir.mkdir(parents=True, exist_ok=True)
                (output_dir / "resumen.txt").write_text(msg + "\n", encoding="utf-8")
                print(msg)
            except Exception:
                pass
            try:
                controller.release_all()
            except Exception:
                pass
            raise PerceptionGuardError(msg)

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
                            try:
                                controller.mouse_move(chunk, 0, allow_large=True)
                            except TypeError:
                                controller.mouse_move(chunk, 0)
                        else:
                            try:
                                controller.mouse_move(0, chunk, allow_large=True)
                            except TypeError:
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
            # diagnóstico frame
            frame_seq = int(fid)
            try:
                frame_hash = _frame_hash_small(frame)
            except Exception:
                frame_hash = "00000000"
            frame_repeated = prev_frame_hash is not None and frame_hash == prev_frame_hash
            if frame_repeated:
                frame_repeated_total += 1
            prev_frame_hash = frame_hash
            try:
                frame_age_ms = round((t0 - frame_t) * 1000.0, 1) if frame_t is not None else 0.0
            except Exception:
                frame_age_ms = 0.0
            frame_age_values.append(float(frame_age_ms))
            # para comparar escena post-destrabe, guardar pre hash si se inicia maniobra
            # se actualizará después de policy si entra en STUCK_MANEUVER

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
            try:
                target = tracker.select_target(effective_cfg.crosshair_xy, effective_cfg.aim_height_frac, switch_target_px=getattr(effective_cfg,'switch_target_px',40), target_hold_s=getattr(effective_cfg,'target_hold_s',0.6), clock=clock)
            except TypeError:
                target = tracker.select_target(effective_cfg.crosshair_xy, effective_cfg.aim_height_frac)
            # det_age / coasting para lazo cerrado
            try:
                det_age_frames = int(target.misses) if target is not None and hasattr(target, "misses") else None
            except Exception:
                det_age_frames = None
            coasting = det_age_frames is not None and det_age_frames > 0

            # getpos: fuente principal (press + poll)
            gp_x = gp_y = gp_z = gp_pitch = gp_yaw = gp_vel = None
            gp_valid = False
            gp_age_s = None
            try:
                if getpos_reader and getpos_tracker is not None:
                    # press F6 cada 1/press_hz si enfocado y no DEAD
                    if now >= getpos_next_press:
                        press_hz = float(getattr(cfg.getpos, "press_hz", 5.0))
                        getpos_next_press = now + (1.0 / press_hz if press_hz > 0 else 0.2)
                        try:
                            is_fg = is_cs2_foreground(cfg.game.window_title, focus_check)
                            alive = bool(getattr(agent_state, "alive", True))
                            if is_fg and alive:
                                controller.press_getpos(press_key=getattr(cfg.getpos, "press_key", "f6"))
                        except Exception:
                            pass
                    # poll cada 1/poll_hz
                    if now >= getpos_next_poll:
                        poll_hz = float(getattr(cfg.getpos, "poll_hz", 20.0))
                        getpos_next_poll = now + (1.0 / poll_hz if poll_hz > 0 else 0.05)
                        r = getpos_reader.read()
                        if r is not None:
                            # capturar prev para dt
                            prev_t = getpos_tracker.last.t_first_seen if getpos_tracker.last else None
                            prev_off = getattr(r, "_offset_start", None)
                            cur_off = getattr(r, "_offset_end", None)
                            if cur_off is None:
                                try:
                                    cur_off = getpos_reader.last_offset
                                except Exception:
                                    cur_off = 0
                            if prev_off is None:
                                prev_off = cur_off
                            st = getpos_tracker.update(r, now)
                            gp_x, gp_y, gp_z = st.x, st.y, st.z
                            gp_pitch, gp_yaw = st.pitch, st.yaw
                            gp_valid = st.pos_valid
                            gp_age_s = st.pos_age_s
                            gp_vel = st.vel_speed
                            # diagnóstico: cada lectura nueva (offset dedup, incluso idéntica)
                            try:
                                import datetime as _dt
                                hora_local = _dt.datetime.now().strftime("%H:%M:%S")
                            except Exception:
                                hora_local = ""
                            # dt desde anterior
                            dt_s = (r.t_first_seen - prev_t) if prev_t is not None else 0.0
                            getpos_diagnostics.append({
                                "hora_local": hora_local,
                                "line_raw": r.line_raw,
                                "x": gp_x, "y": gp_y, "z": gp_z,
                                "pitch": gp_pitch, "yaw": gp_yaw,
                                "vel_speed": gp_vel, "age_s": gp_age_s,
                                "t": now,
                                "offset": cur_off,
                                "dt": dt_s,
                                "t_first_seen": r.t_first_seen,
                            })
                        else:
                            # sin lectura nueva, envejecer
                            st = getpos_tracker.update(None, now)
                            gp_valid = st.pos_valid
                            gp_age_s = st.pos_age_s
                            if st.x is not None:
                                gp_x, gp_y, gp_z = st.x, st.y, st.z
                                gp_pitch, gp_yaw = st.pitch, st.yaw
                                gp_vel = st.vel_speed
            except Exception:
                pass
            # tracking pos_valid para guardia 2.0s y resumen
            try:
                total_ticks_pos += 1
                if gp_valid:
                    pos_valid_true_ticks += 1
                    pos_invalid_since = None
                else:
                    # si getpos deshabilitado, no contar como sin posición? Pero si enabled y pos_valid False, contar
                    if getpos_reader is not None and getattr(getattr(cfg, 'getpos', None), 'enabled', True):
                        if pos_invalid_since is None:
                            pos_invalid_since = now
                        # acumular segundos sin posición (aprox delta)
                        try:
                            delta = now - last_tick_time
                            if delta > 0 and delta < 1.0:
                                seconds_without_pos += delta
                        except Exception:
                            pass
                    # else no getpos, no contar
                last_tick_time = now
            except Exception:
                pass
            # showpos lectura a showpos_hz (respaldo, solo si enabled)
            sp_x = sp_y = sp_z = sp_pitch = sp_yaw = sp_vel = None
            sp_valid = False
            sp_age_ms = None
            try:
                if showpos_reader and showpos_tracker is not None and now >= showpos_next_t:
                    hz = float(getattr(cfg.showpos, "hz", 5.0))
                    showpos_next_t = now + (1.0 / hz if hz > 0 else 0.2)
                    try:
                        roi_bgr = capture.grab_roi(cfg.showpos.roi)  # type: ignore
                        r = showpos_reader.read(roi_bgr, t_monotonic=now)
                        alive = bool(getattr(agent_state, "alive", True))
                        tr = showpos_tracker.update(r, alive=alive)
                        if tr.valid:
                            sp_x, sp_y, sp_z = tr.x, tr.y, tr.z
                            sp_pitch, sp_yaw, sp_vel = tr.pitch, tr.yaw, tr.vel
                            sp_valid = True
                            try:
                                sp_age_ms = int((now - tr.t_monotonic) * 1000)
                            except Exception:
                                sp_age_ms = 0
                        else:
                            if showpos_tracker.last and showpos_tracker.last.valid:
                                sp_x, sp_y, sp_z = showpos_tracker.last.x, showpos_tracker.last.y, showpos_tracker.last.z
                                sp_pitch, sp_yaw, sp_vel = showpos_tracker.last.pitch, showpos_tracker.last.yaw, showpos_tracker.last.vel
                                try:
                                    sp_age_ms = int((now - showpos_tracker.last.t_monotonic) * 1000)
                                except Exception:
                                    sp_age_ms = None
                    except Exception:
                        pass
            except Exception:
                pass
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

            # actualizar ventana para log de stuck_window_frac_actual (runner)
            try:
                stuck_window_history.append((now, motion_score))
                try:
                    window_s = float(getattr(effective_cfg, "stuck_time_s", 1.5))
                except Exception:
                    window_s = 1.5
                cutoff = now - window_s
                while stuck_window_history and stuck_window_history[0][0] < cutoff:
                    stuck_window_history.pop(0)
                total_w = len(stuck_window_history)
                if total_w >= 5:
                    low_w = sum(1 for _, ms in stuck_window_history if ms is not None and ms < getattr(effective_cfg, "stuck_motion_thresh", 2.5))
                    frac_w = low_w / total_w if total_w else 0.0
                else:
                    frac_w = 0.0
                metrics_state["stuck_window_frac_actual"] = round(float(frac_w), 2)
            except Exception:
                metrics_state["stuck_window_frac_actual"] = 0.0
            # 2a: medir giro por visión (160x90 phaseCorrelate)
            vision_yaw_deg = None
            vision_conf = 0.0
            try:
                if prev_frame is not None:
                    from cs2bot.agent.vision_yaw import estimate_yaw_deg
                    # counts_per_px ya calibrado
                    cpx = getattr(effective_cfg, 'counts_per_px_x', 4.0)
                    fov = getattr(effective_cfg, 'fov_h_deg', 106.0)
                    w = int(cfg.capture.width)
                    iz = getattr(effective_cfg, 'ignore_zones', None)
                    vy, vc = estimate_yaw_deg(prev_frame, frame, cpx, fov, w, iz)
                    if vy is not None:
                        vision_yaw_deg = vy
                        vision_conf = vc
            except Exception:
                pass
            # policy con motion_score + diagnósticos
            # extraer posición GSI si existe
            gsi_pos = None
            gsi_yaw = None
            try:
                gs_tmp = gsi_server.latest() if gsi_server else None
                if gs_tmp and gs_tmp.player and gs_tmp.player.position:
                    gsi_pos = list(gs_tmp.player.position)
                if gs_tmp and gs_tmp.player and gs_tmp.player.forward:
                    import math as _m
                    try:
                        fx = float(gs_tmp.player.forward[0]); fy = float(gs_tmp.player.forward[1])
                        gsi_yaw = _m.degrees(_m.atan2(fy, fx))
                    except Exception:
                        pass
            except Exception:
                pass
            try:
                action = policy.update(
                    agent_state, confirmed, unconfirmed, target, frame_t,
                    diff_history=diff_history, motion_score=motion_score, motion_time_s=metrics_state.get("stuck_accum_s"),
                    frame_seq=frame_seq, frame_repeated=frame_repeated, det_age_frames=det_age_frames, coasting=coasting, frame_hash=frame_hash,
                    gsi_pos=gsi_pos, gsi_yaw=gsi_yaw,
                    vision_yaw_deg=vision_yaw_deg, vision_confidence=vision_conf,
                )
            except Exception as e:
                logger.error(f"Policy error: {e}")
                action = Action(state=policy.state.value)
            # ETAPA B nav integration: heat, visited, blocked, replans, heading
            # P5: si pos_valid false >2s, no ejecutar locomotion (bloquear W/mouse)
            _skip_nav_move = False
            try:
                if getattr(cfg, "getpos", None) and getattr(cfg.getpos, "enabled", True):
                    if not gp_valid and pos_invalid_since is not None and (now - pos_invalid_since) > 2.0:
                        _skip_nav_move = True
            except Exception:
                pass
            # reset nav diag per tick
            nav_diag_area = None
            nav_diag_goal_area = None
            nav_diag_goal_x = None
            nav_diag_goal_y = None
            nav_diag_path_len = None
            nav_diag_wp_idx = None
            nav_diag_wp_x = None
            nav_diag_wp_y = None
            nav_diag_phase = "idle"
            nav_diag_heading_err = None
            nav_diag_cmd_forward = False
            nav_diag_cmd_dx = 0
            # nav_diag_event se mantiene None salvo evento explícito en este tick
            nav_diag_event = None
            if nav_policy is not None and nav_mesh is not None:
                try:
                    # current pos for nav (getpos preferred)
                    nav_x = gp_x if gp_valid and gp_x is not None else (gsi_pos[0] if gsi_pos else None)
                    nav_y = gp_y if gp_valid and gp_y is not None else (gsi_pos[1] if gsi_pos else None)
                    nav_z = gp_z if gp_valid and gp_z is not None else (gsi_pos[2] if gsi_pos and len(gsi_pos)>2 else 0)
                    nav_yaw = gp_yaw if gp_valid and gp_yaw is not None else (gsi_yaw if gsi_yaw is not None else 0)
                    nav_vel = gp_vel if gp_valid and gp_vel is not None else 0
                    current_area = None
                    if nav_x is not None and nav_y is not None and nav_z is not None:
                        # eye z for area_at
                        cur_area_obj = nav_mesh.area_at(nav_x, nav_y, nav_z + nav_mesh.eye_height_u if nav_z is not None else nav_z)
                        if cur_area_obj is None and nav_z is not None:
                            cur_area_obj = nav_mesh.area_at(nav_x, nav_y, nav_z)
                        if cur_area_obj is not None:
                            current_area = cur_area_obj.index
                            nav_diag_area = current_area
                            nav_policy.on_area_change(current_area, now)
                            nav_visited_set.add(current_area)
                            try:
                                nav_policy.record_heading(nav_yaw)
                                nav_heading_samples.append(float(nav_yaw))
                            except Exception:
                                pass
                    # observe heat (ENGAGE)
                    try:
                        nav_policy.observe(current_area, confirmed, action.state, now)
                    except Exception:
                        pass
                    try:
                        w_pressed = "forward" in pressed_keys or getattr(action, 'forward', False)
                        edge = nav_policy.check_stuck(w_pressed, float(nav_vel or 0), now)
                        if edge is not None:
                            nav_blocked_set.add(edge)
                            try:
                                controller.key_down(cfg.keys.back)
                                if hasattr(controller, 'pause'):
                                    controller.pause(0.2)
                                else:
                                    time.sleep(0.2)
                                controller.key_up(cfg.keys.back)
                            except Exception:
                                pass
                            nav_current_path = None
                            nav_current_goal = None
                            nav_replans += 1
                            nav_diag_phase = "back"
                            nav_diag_event = f"blocked_edge:{edge[0]}-{edge[1]}"
                            nav_event_counts[nav_diag_event] = nav_event_counts.get(nav_diag_event,0)+1
                    except Exception as e:
                        logger.debug(f"nav stuck check error {e}")
                    # progress independiente de W: desplazamiento <60 en 3s => stall
                    try:
                        if nav_x is not None and nav_y is not None:
                            prog = nav_policy.check_progress((float(nav_x), float(nav_y), float(nav_z or 0)), now)
                            if prog == "progress_stall":
                                # si heading >20 corregir giro, else bloquear arista
                                try:
                                    herr = float(nav_diag_heading_err or 0)
                                    thresh = float(getattr(getattr(cfg, 'nav', None), 'progress_heading_thresh_deg', 20.0))
                                except:
                                    herr, thresh = 0, 20.0
                                if abs(herr) > thresh:
                                    nav_diag_event = "progress_stall"
                                    nav_event_counts[nav_diag_event] = nav_event_counts.get(nav_diag_event,0)+1
                                    # no bloquea, solo replan para corregir giro
                                    nav_current_path = None
                                    nav_replans += 1
                                else:
                                    edge = nav_policy._last_edge
                                    if edge:
                                        nav_blocked_set.add(edge)
                                        nav_policy.blocked_edges.add(edge)
                                        nav_policy.blocked_edges.add((edge[1], edge[0]))
                                    nav_diag_event = f"blocked_edge:{edge[0]}-{edge[1]}" if edge else "progress_stall"
                                    nav_event_counts[nav_diag_event] = nav_event_counts.get(nav_diag_event,0)+1
                                    nav_current_path = None
                                    nav_replans += 1
                    except Exception as e:
                        logger.debug(f"progress check error {e}")
                    # goal selection and locomotion when PATROL
                    if action.state == "PATROL" and current_area is not None:
                        if nav_without_goal_start is None:
                            nav_without_goal_start = now
                        # if no path or completed, select new goal
                        need_new = False
                        if nav_current_path is None:
                            need_new = True
                        elif nav_locomotion is not None and hasattr(nav_locomotion, '_idx'):
                            try:
                                if nav_locomotion._idx >= len(nav_current_path):
                                    need_new = True
                            except Exception:
                                need_new = True
                        if need_new:
                            try:
                                goal_idx = nav_policy.select_goal(current_area)
                                nav_current_goal = goal_idx
                                nav_diag_goal_area = goal_idx
                                try:
                                    gx, gy, _ = nav_mesh.areas[goal_idx].center
                                    nav_diag_goal_x = float(gx); nav_diag_goal_y = float(gy)
                                except: pass
                                nav_diag_event = "goal_picked"
                                nav_event_counts[nav_diag_event] = nav_event_counts.get(nav_diag_event,0)+1
                                if nav_without_goal_start is not None:
                                    without = now - nav_without_goal_start
                                    if without > nav_max_without_goal:
                                        nav_max_without_goal = without
                                    nav_without_goal_start = None
                                blocked_for_route = set(nav_policy.blocked_edges) | nav_blocked_set
                                path_idx = nav_router.route(current_area, goal_idx, blocked_for_route)
                                if path_idx is not None:
                                    nav_current_path = [nav_mesh.areas[i].center for i in path_idx]
                                    if nav_locomotion:
                                        nav_locomotion._path = None
                                        nav_locomotion._idx = 0
                                    nav_diag_path_len = len(nav_current_path)
                                    nav_diag_wp_idx = nav_locomotion._idx if nav_locomotion else 0
                                    if nav_current_path:
                                        nav_diag_wp_x = float(nav_current_path[0][0]); nav_diag_wp_y = float(nav_current_path[0][1])
                                else:
                                    nav_current_path = None
                                    nav_diag_path_len = 0
                                    nav_diag_event = f"no_goal:no_route:{current_area}->{goal_idx}"
                                    nav_event_counts[nav_diag_event] = nav_event_counts.get(nav_diag_event,0)+1
                                    if nav_without_goal_start is None:
                                        nav_without_goal_start = now
                            except Exception as e:
                                logger.debug(f"nav goal select failed {e}")
                                nav_diag_event = f"no_goal:exception:{e}"
                                nav_event_counts[nav_diag_event] = nav_event_counts.get(nav_diag_event,0)+1
                        if not _skip_nav_move and nav_current_path is not None and nav_locomotion is not None and nav_x is not None:
                            try:
                                loco_pos = (nav_x, nav_y, nav_z, nav_yaw)
                                loco_res = nav_locomotion.step(loco_pos, nav_current_path, now)
                                # diagnostics
                                try:
                                    err = loco_res.get("error")
                                    if err is not None:
                                        nav_diag_heading_err = float(err)
                                    nav_diag_wp_idx = getattr(nav_locomotion, '_idx', 0)
                                    nav_diag_path_len = len(nav_current_path) - nav_diag_wp_idx if nav_current_path else 0
                                    if nav_current_path and nav_diag_wp_idx < len(nav_current_path):
                                        nav_diag_wp_x = float(nav_current_path[nav_diag_wp_idx][0]); nav_diag_wp_y = float(nav_current_path[nav_diag_wp_idx][1])
                                    # phase mapping
                                    if loco_res.get("replan"):
                                        nav_diag_phase = "recovery"
                                        nav_diag_event = "replan:loco_recovery"
                                        nav_event_counts[nav_diag_event] = nav_event_counts.get(nav_diag_event,0)+1
                                    elif loco_res.get("sweep"):
                                        nav_diag_phase = "sweep"
                                        nav_diag_cmd_forward = False
                                    elif loco_res.get("turn"):
                                        nav_diag_phase = "turn"
                                        # estimar cmd_dx desde error con signo real (centralizado)
                                        try:
                                            from cs2bot.nav.yaw import counts_for_yaw_delta
                                            cpx = getattr(effective_cfg, 'counts_per_px_x', 4.0)
                                            fov = float(getattr(effective_cfg, 'fov_h_deg', 106.0))
                                            w = int(cfg.capture.width)
                                            import math as _m
                                            f_px = (w/2.0)/_m.tan(_m.radians(fov/2.0))
                                            px_per_deg = f_px * _m.pi/180.0
                                            cpd = float(cpx)*px_per_deg
                                            nav_diag_cmd_dx = counts_for_yaw_delta(float(err or 0), cpd)
                                        except: nav_diag_cmd_dx = 0
                                        nav_diag_cmd_forward = False
                                    elif loco_res.get("forward"):
                                        nav_diag_phase = "advance"
                                        nav_diag_cmd_forward = True
                                        nav_diag_cmd_dx = 0
                                    elif loco_res.get("recovery"):
                                        nav_diag_phase = "recovery"
                                        nav_diag_cmd_forward = False
                                    else:
                                        nav_diag_phase = "idle"
                                except: pass
                                if loco_res.get("replan"):
                                    nav_current_path = None
                                    nav_replans += 1
                                    if nav_without_goal_start is None:
                                        nav_without_goal_start = now
                                    nav_diag_event = "replan:loco"
                                    nav_event_counts[nav_diag_event] = nav_event_counts.get(nav_diag_event,0)+1
                                elif loco_res.get("turn") or loco_res.get("forward") or loco_res.get("sweep") or loco_res.get("recovery"):
                                    action.forward = False
                                    action.mouse_dx = 0
                                    action._nav_handled = True
                            except Exception as e:
                                logger.debug(f"loco step error {e}")
                                nav_diag_event = f"replan:exception:{e}"
                                nav_event_counts[nav_diag_event] = nav_event_counts.get(nav_diag_event,0)+1
                    else:
                        # ENGAGE/ACQUIRE/SEARCH: limpiar W y giros pendientes
                        try:
                            if nav_locomotion:
                                nav_locomotion._ensure_forward(False)
                            controller.key_up(cfg.keys.forward)
                        except:
                            pass
                        if nav_without_goal_start is not None:
                            without = now - nav_without_goal_start
                            if without > nav_max_without_goal:
                                nav_max_without_goal = without
                            nav_without_goal_start = None
                except Exception as e:
                    logger.debug(f"nav integration error {e}")
                    nav_diag_event = f"replan:nav_error:{e}"
                    nav_event_counts[nav_diag_event] = nav_event_counts.get(nav_diag_event,0)+1

            # finalizar nav diag por tick
            try:
                if action.state == "PATROL" and nav_current_path is None:
                    if nav_diag_phase == "idle":
                        nav_diag_phase = "no_goal"
                        if nav_diag_event is None:
                            reason = "no_path" if 'current_area' in locals() and current_area is not None else "no_area"
                            nav_diag_event = f"no_goal:{reason}"
                            nav_event_counts[nav_diag_event] = nav_event_counts.get(nav_diag_event,0)+1
                # tracking tiempo por fase
                if nav_phase_last != nav_diag_phase:
                    if nav_phase_last is not None:
                        try:
                            dur = now - nav_phase_start
                            nav_phase_time[nav_phase_last] = nav_phase_time.get(nav_phase_last,0.0)+dur
                        except: pass
                    nav_phase_last = nav_diag_phase
                    nav_phase_start = now
                # goal reached
                try:
                    if nav_current_path is not None and getattr(nav_locomotion,'_idx',0) >= len(nav_current_path):
                        if nav_diag_event is None:
                            nav_diag_event = "goal_reached"
                            nav_event_counts["goal_reached"] = nav_event_counts.get("goal_reached",0)+1
                except: pass
                # actualizar diag goal/path si no se setearon
                try:
                    if nav_diag_goal_area is None and nav_current_goal is not None:
                        nav_diag_goal_area = nav_current_goal
                        try:
                            gx,gy,_ = nav_mesh.areas[nav_current_goal].center
                            nav_diag_goal_x = float(gx); nav_diag_goal_y = float(gy)
                        except: pass
                    if nav_diag_path_len is None and nav_current_path is not None:
                        nav_diag_path_len = len(nav_current_path) - (getattr(nav_locomotion,'_idx',0) if nav_locomotion else 0)
                except: pass
            except: pass

            # A6+P5: si pos_valid false >2s, no avanzar a ciegas (bloquear W/mouse)
            try:
                use_getpos = getattr(cfg, "getpos", None) and getattr(cfg.getpos, "enabled", True)
                if use_getpos:
                    invalid_dur = None
                    if not gp_valid and pos_invalid_since is not None:
                        try:
                            invalid_dur = now - pos_invalid_since
                        except Exception:
                            invalid_dur = None
                    if not gp_valid and invalid_dur is not None and invalid_dur > 2.0:
                        if getattr(action, "forward", False):
                            action.forward = False
                            try:
                                action.stuck_reason = "no_pos"
                            except Exception:
                                pass
                        try:
                            if getattr(action, "mouse_dx", 0):
                                action.mouse_dx = 0
                            if getattr(action, "mouse_dy", 0):
                                action.mouse_dy = 0
                        except Exception:
                            pass
                        try:
                            if "forward" in pressed_keys and hasattr(controller, "key_up"):
                                controller.key_up(cfg.keys.forward)
                                pressed_keys.discard("forward")
                        except Exception:
                            pass
                        logger.info(f"Detenido: pos_valid=false >2s dur={invalid_dur:.1f}s age={gp_age_s}")
                elif showpos_reader:
                    if not sp_valid and getattr(action, "forward", False):
                        action.forward = False
            except Exception:
                pass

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

            # ejecutar acción (incluye burst) - si nav ya manejó movimiento, no duplicar
            if not getattr(action, '_nav_handled', False):
                apply_action(action)
            else:
                # nav handled movement, still handle fire via apply_action fire logic? For PATROL no fire
                # we already did movement, so skip
                pass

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
                if getattr(action, "fire", False):
                    fire_reason_log = "fire"
                else:
                    fire_reason_log = "no_target"
            # aim_reason
            aim_reason_log = getattr(action, "aim_reason", None)
            if aim_reason_log is None:
                # inferir si no seteado: si hay target y no hay fire, etc.
                if getattr(action, "mouse_dx", 0) == 0 and getattr(action, "mouse_dy", 0) == 0:
                    aim_reason_log = "deadzone" if target else "no_target"
                    # corregir si estamos en ENGAGE pero sin movimiento por coasting
                    if getattr(action, "coasting", False):
                        aim_reason_log = "coasting"
                else:
                    aim_reason_log = "aim"
            weapon_log = getattr(agent_state, "weapon", None) or getattr(agent_state, "weapon_name", None)
            # contar por motivo
            try:
                fire_reason_counts[fire_reason_log] = fire_reason_counts.get(fire_reason_log, 0) + 1
            except Exception:
                pass
            try:
                aim_reason_counts[aim_reason_log] = aim_reason_counts.get(aim_reason_log, 0) + 1
            except Exception:
                pass
            # stuck_window_frac_actual del policy si existe
            try:
                stuck_window_frac_actual = float(getattr(policy, "_stuck_window_frac_actual", metrics_state.get("stuck_window_frac_actual", 0.0)))
            except Exception:
                stuck_window_frac_actual = float(metrics_state.get("stuck_window_frac_actual", 0.0))
            # F: campos adicionales para log.jsonl
            try:
                _turn_cmd = getattr(action, "turn_deg_commanded", None)
                _turn_meas = getattr(action, "turn_deg_measured", None)
                if _turn_meas is None and vision_yaw_deg is not None:
                    _turn_meas = vision_yaw_deg
                _yaw_est = getattr(policy, "yaw_est", None)
                _explore_yaw = getattr(action, "explore_target_yaw", None)
            except Exception:
                _turn_cmd=None; _turn_meas=None; _yaw_est=None; _explore_yaw=None
            # compute state timings
            try:
                state_elapsed_s = round(now - policy.state_enter_t, 3)
            except Exception:
                state_elapsed_s = 0.0
            try:
                acquire_elapsed_s = round(now - policy.state_enter_t, 3) if policy.state.value=="ACQUIRE" else None
            except Exception:
                acquire_elapsed_s=None
            log_entry = {
                "t": round(now - start_t, 3),
                "state": action.state,
                "state_elapsed_s": state_elapsed_s,
                "acquire_elapsed_s": acquire_elapsed_s,
                "watchdog_reason": getattr(action, "watchdog_reason", None),
                "mouse_dx": int(action.mouse_dx),
                "mouse_dy": int(action.mouse_dy),
                "stuck_reason": getattr(action, "stuck_reason", None),
                "turn_deg_commanded": _turn_cmd,
                "turn_deg_measured": _turn_meas,
                "yaw_est": _yaw_est,
                "explore_target_yaw": _explore_yaw,
                "frame_seq": int(frame_seq) if 'frame_seq' in locals() else int(frame_count),
                "frame_age_ms": float(frame_age_ms) if 'frame_age_ms' in locals() else 0.0,
                "frame_hash": str(frame_hash) if 'frame_hash' in locals() else "",
                "frame_repeated": bool(frame_repeated) if 'frame_repeated' in locals() else False,
                "det_age_frames": int(det_age_frames) if det_age_frames is not None else None,
                "coasting": bool(getattr(action, "coasting", False) if hasattr(action, "coasting") else bool(coasting) if 'coasting' in locals() else False),
                "dets_raw": len(dets_raw),
                "dets_filt": len(dets_filt),
                "motion_score": metrics_state.get("motion_score"),
                "stuck_candidate": metrics_state.get("stuck_candidate", False),
                "stuck_accum_s": metrics_state.get("stuck_accum_s", 0.0),
                "stuck_window_frac_actual": stuck_window_frac_actual,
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
                "aim_reason": aim_reason_log,
                "sp_x": sp_x,
                "sp_y": sp_y,
                "sp_z": sp_z,
                "sp_pitch": sp_pitch,
                "sp_yaw": sp_yaw,
                "sp_vel": sp_vel,
                "sp_valid": sp_valid,
                "sp_age_ms": sp_age_ms,
                "pos_x": (gp_x if gp_valid else (gsi_pos[0] if gsi_pos and len(gsi_pos)>=1 else None)),
                "pos_y": (gp_y if gp_valid else (gsi_pos[1] if gsi_pos and len(gsi_pos)>=2 else None)),
                "pos_z": gp_z if gp_valid else None,
                "pos_yaw": gp_yaw if gp_valid else None,
                "pos_pitch": gp_pitch if gp_valid else None,
                "pos_vel": gp_vel if gp_valid else None,
                "pos_valid": gp_valid,
                "pos_source": ("getpos" if gp_valid else ("gsi" if gsi_pos else "none")),
                "pos_age_s": gp_age_s,
                "latency_inf_ms": round((t_inf_end - t_inf_start) * 1000.0, 2),
                "latency_e2e_ms": round((t1 - t0) * 1000.0, 2),
                "yaw": gsi_yaw,
                "alive": agent_state.alive,
                "ammo_clip": agent_state.ammo_clip,
                "weapon": weapon_log,
                # P1 nav diagnostics
                "nav_area": nav_diag_area if 'nav_diag_area' in locals() else None,
                "nav_goal_area": nav_diag_goal_area if 'nav_diag_goal_area' in locals() else None,
                "nav_goal_x": nav_diag_goal_x if 'nav_diag_goal_x' in locals() else None,
                "nav_goal_y": nav_diag_goal_y if 'nav_diag_goal_y' in locals() else None,
                "nav_path_len": nav_diag_path_len if 'nav_diag_path_len' in locals() else None,
                "nav_wp_idx": nav_diag_wp_idx if 'nav_diag_wp_idx' in locals() else None,
                "nav_wp_x": nav_diag_wp_x if 'nav_diag_wp_x' in locals() else None,
                "nav_wp_y": nav_diag_wp_y if 'nav_diag_wp_y' in locals() else None,
                "nav_phase": nav_diag_phase if 'nav_diag_phase' in locals() else None,
                "nav_heading_err_deg": nav_diag_heading_err if 'nav_diag_heading_err' in locals() else None,
                "nav_cmd_forward": nav_diag_cmd_forward if 'nav_diag_cmd_forward' in locals() else False,
                "nav_cmd_dx": nav_diag_cmd_dx if 'nav_diag_cmd_dx' in locals() else 0,
                "nav_event": nav_diag_event if 'nav_diag_event' in locals() else None,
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
            # save-raw cada ~0.7s frames sin anotar ENGAGE/ACQUIRE/baja conf <0.45 + txt YOLO
            if save_raw_dir is not None and save_raw_enabled:
                try:
                    save_raw_dir.mkdir(parents=True, exist_ok=True)
                    # check espacio: si disco <100MB avisar pero seguir?
                    try:
                        import shutil as _shu
                        free = _shu.disk_usage(str(save_raw_dir)).free
                        if free < 100*1024*1024:
                            print(f"Aviso: poco espacio en disco para save-raw ({free//1024//1024}MB libres)")
                    except Exception:
                        pass
                    should_raw = False
                    if (now - last_save_raw_t) >= save_raw_interval and save_raw_count < save_raw_max:
                        # condicion: ENGAGE/ACQUIRE o baja conf <0.45
                        low_conf = (best_det_conf is not None and float(best_det_conf) < 0.45) or (target_conf is not None and float(target_conf) < 0.45)
                        if action.state in ("ENGAGE", "ACQUIRE") or low_conf:
                            should_raw = True
                    if should_raw:
                        # guardar frame sin anotar
                        import cv2 as _cv2
                        sec = int(now - start_t)
                        fname = f"raw_{save_raw_count+1:06d}_t{sec:03d}s_{action.state}.jpg"
                        out_path = save_raw_dir / fname
                        _cv2.imwrite(str(out_path), frame)
                        # pseudo-etiquetas YOLO txt
                        txt_path = out_path.with_suffix('.txt')
                        h,w = frame.shape[:2] if hasattr(frame,'shape') else (effective_cfg.capture.width if False else (720,1280))
                        # usar dets_raw como pseudo
                        lines_txt=[]
                        for d in dets_raw:
                            # YOLO formato: cls cx cy w h normalizado
                            cx = (d.x1 + d.x2)/2.0 / w if w else 0
                            cy = (d.y1 + d.y2)/2.0 / h if h else 0
                            bw = (d.x2 - d.x1) / w if w else 0
                            bh = (d.y2 - d.y1) / h if h else 0
                            lines_txt.append(f"{d.cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                        txt_path.write_text("\n".join(lines_txt)+("\n" if lines_txt else ""), encoding="utf-8")
                        save_raw_count += 1
                        last_save_raw_t = now
                        if save_raw_count >= save_raw_max:
                            print(f"Aviso: save-raw alcanzó máximo {save_raw_max} frames")
                except Exception as e:
                    try:
                        print(f"save-raw error: {e}")
                    except Exception:
                        pass
            # actualizar prev_frame al FINAL del tick (evita comparar frame consigo mismo)
            try:
                prev_frame = frame.copy() if hasattr(frame, "copy") else frame
            except Exception:
                try:
                    prev_frame = frame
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
            # flush nav phase
            try:
                if 'nav_phase_last' in locals() and nav_phase_last is not None:
                    dur2 = now - nav_phase_start
                    nav_phase_time[nav_phase_last] = nav_phase_time.get(nav_phase_last, 0.0) + dur2
            except: pass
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
    # watchdogs por estado
    try:
        wd = getattr(policy, "watchdog_count", {})
        if wd:
            for k,v in wd.items():
                lines.append(f"watchdogs {k}: {v}")
                # alias for resumen.txt contador
                lines.append(f"watchdog_{k}: {v}")
        else:
            # asegurar claves existen para diagnóstico
            for k in ["ACQUIRE","SEARCH","REACT","RELOAD"]:
                if k not in wd:
                    lines.append(f"watchdogs {k}: 0")
    except Exception:
        pass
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
    # F: giro medio comandado/medido, tiempo máximo trabado, atascos por motivo ya arriba
    try:
        # leer log.jsonl para calcular promedios si existe
        import json as _js
        lp = output_dir / "log.jsonl"
        cmds=[]; meass=[]; max_trab=0.0
        if lp.exists():
            for line in lp.read_text(encoding="utf-8").splitlines():
                try:
                    e=_js.loads(line)
                    if e.get("turn_deg_commanded") is not None:
                        cmds.append(float(e["turn_deg_commanded"]))
                    if e.get("turn_deg_measured") is not None:
                        meass.append(float(e["turn_deg_measured"]))
                except Exception:
                    pass
            # max trabado continuo: agrupar estados STUCK_MANEUVER
            # usar state_time ya tiene total, pero queremos max continuo
            # aproximar con max_racha o duraciones STUCK_MANEUVER
            durs = state_durations.get("STUCK_MANEUVER",[])
            if durs:
                max_trab = max(durs)
        if cmds:
            lines.append(f"giro medio comandado: {sum(cmds)/len(cmds):.1f}° (n={len(cmds)})")
        if meass:
            lines.append(f"giro medio medido: {sum(meass)/len(meass):.1f}° (n={len(meass)})")
        if max_trab>0:
            lines.append(f"tiempo máximo trabado: {max_trab:.2f}s")
    except Exception:
        pass
    # diagnóstico fuego: conteo por fire_reason
    try:
        all_reasons = ["fire","out_of_tolerance","ammo_empty","ammo_unknown","shot_interval","burst_pause","reloading","no_target","no_fire_flag","stale_track"]
        parts = []
        for r in all_reasons:
            c = fire_reason_counts.get(r, 0)
            parts.append(f"{r}={c}")
        for k, v in fire_reason_counts.items():
            if k not in all_reasons:
                parts.append(f"{k}={v}")
        lines.append("fire_reason_counts: " + ", ".join(parts))
        for r in all_reasons:
            if fire_reason_counts.get(r, 0) > 0 or r in ("fire","out_of_tolerance"):
                lines.append(f"  fire_reason {r}: {fire_reason_counts.get(r,0)}")
    except Exception:
        pass
    try:
        all_aim = ["aim","deadzone","coasting","max_step_clipped","waiting_settle"]
        parts_a = []
        for r in all_aim:
            c = aim_reason_counts.get(r, 0)
            parts_a.append(f"{r}={c}")
        for k, v in aim_reason_counts.items():
            if k not in all_aim:
                parts_a.append(f"{k}={v}")
        lines.append("aim_reason_counts: " + ", ".join(parts_a))
        for r in all_aim:
            if aim_reason_counts.get(r,0) > 0 or r=="aim":
                lines.append(f"  aim_reason {r}: {aim_reason_counts.get(r,0)}")
    except Exception:
        pass
    try:
        med_age = statistics.median(frame_age_values) if frame_age_values else 0.0
        lines.append(f"frames_repetidos: {frame_repeated_total}")
        lines.append(f"mediana_frame_age_ms: {med_age:.1f}")
    except Exception:
        pass
    try:
        fps_cap = float(getattr(cap_thread, 'fps', 0.0) or 0.0)
        lines.append(f"FPS captura: {fps_cap:.1f}")
    except Exception:
        pass
    try:
        fps_inf = float(getattr(detector, 'fps', 0.0) or 0.0)
        lines.append(f"FPS inferencia: {fps_inf:.1f}")
    except Exception:
        pass
    try:
        lines.append(f"FPS e2e: {fps_e2e:.1f}")
    except Exception:
        pass
    try:
        med_inf = float(getattr(detector, 'avg_latency_ms', 0.0) or 0.0)
        lines.append(f"latencia_inferencia_ms_mediana: {med_inf:.1f}")
    except Exception:
        pass
    try:
        # stuck_retries desde policy
        retries = int(getattr(policy, "stuck_retries", 0))
        lines.append(f"stuck_retries: {retries}")
    except Exception:
        pass
    try:
        # para compat, también reportar mediana frame_age en métrica
        lines.append(f"stuck_window_frac_actual_mediana: {metrics_state.get('stuck_window_frac_actual',0.0):.2f}")
    except Exception:
        pass
    # getpos diagnostico
    try:
        import json as _js2
        lp2 = output_dir / "log.jsonl"
        src_counts = {"getpos": 0, "gsi": 0, "none": 0}
        valid_cnt = 0
        ages = []
        if lp2.exists():
            for line in lp2.read_text(encoding="utf-8").splitlines():
                try:
                    e = _js2.loads(line)
                    s = e.get("pos_source", "none")
                    if s in src_counts:
                        src_counts[s] += 1
                    if e.get("pos_valid"):
                        valid_cnt += 1
                    if e.get("pos_age_s") is not None:
                        ages.append(float(e["pos_age_s"]))
                except Exception:
                    pass
        total_l = sum(src_counts.values()) or 1
        lines.append(f"pos_source getpos={src_counts['getpos']} gsi={src_counts['gsi']} none={src_counts['none']} total={total_l}")
        lines.append(f"pos_valid_true: {valid_cnt}/{total_l}")
        if ages:
            import statistics as _st
            lines.append(f"pos_age_s_mediana: {_st.median(ages):.3f}")
        if getpos_diagnostics:
            gp_path = output_dir / "getpos.txt"
            out_lines = []
            for d in getpos_diagnostics:
                off = d.get("offset", 0)
                dt = d.get("dt", 0.0)
                out_lines.append(f"{d['hora_local']} | off={off} dt={dt:.3f}s | {d['line_raw']} -> ({d['x']:.1f},{d['y']:.1f},{d['z']:.1f}) yaw={d['yaw']:.1f} pitch={d['pitch']:.1f}")
            gp_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
            # métricas resumen getpos
            try:
                lineas_nuevas = len(getpos_diagnostics)
                lecturas_validas = lineas_nuevas  # todas válidas por definición
                descartadas = getattr(getpos_tracker, "discarded_old", 0) if getpos_tracker else 0
                # dt promedio entre líneas
                dts = [d.get("dt", 0) for d in getpos_diagnostics[1:]]
                dt_prom = sum(dts)/len(dts) if dts else 0.0
                lines.append(f"lineas_nuevas: {lineas_nuevas}")
                lines.append(f"lecturas_validas: {lecturas_validas}")
                lines.append(f"descartadas_por_edad: {descartadas}")
                lines.append(f"dt_promedio_entre_lineas_s: {dt_prom:.3f}")
            except Exception:
                pass
        elif getpos_reader is not None:
            (output_dir / "getpos.txt").write_text("(sin lecturas getpos en este run; verificar bind f6 y sv_cheats 1 y console.log)\n", encoding="utf-8")
            try:
                lines.append(f"lineas_nuevas: 0")
                lines.append(f"lecturas_validas: 0")
                lines.append(f"descartadas_por_edad: {getattr(getpos_tracker,'discarded_old',0) if getpos_tracker else 0}")
                lines.append(f"dt_promedio_entre_lineas_s: 0.000")
            except Exception:
                pass
        # P5 guardia percepción resumen: lecturas totales/distintas/fracción pos_valid + segundos sin posición (siempre, incluso si no hubo getpos)
        try:
            total = int(total_ticks_pos) if 'total_ticks_pos' in locals() else 0
            valid_true = int(pos_valid_true_ticks) if 'pos_valid_true_ticks' in locals() else 0
            frac = (valid_true / total) if total > 0 else 0.0
            try:
                if getpos_diagnostics:
                    offs = set(d.get("offset", 0) for d in getpos_diagnostics)
                    distintas = len(offs)
                    if distintas <= 1 and len(getpos_diagnostics) > 1:
                        pos_set = set((round(d.get("x",0),1), round(d.get("y",0),1), round(d.get("z",0),1)) for d in getpos_diagnostics)
                        distintas = len(pos_set)
                else:
                    distintas = 0
            except Exception:
                distintas = 0
            sec_sin = float(seconds_without_pos) if 'seconds_without_pos' in locals() else 0.0
            lines.append(f"lecturas totales: {total}")
            lines.append(f"lecturas distintas: {distintas}")
            lines.append(f"fracción pos_valid: {frac:.2f} ({valid_true}/{total})")
            lines.append(f"pos_valid fracción: {frac:.2f}")
            lines.append(f"segundos sin posición: {sec_sin:.1f}s")
        except Exception:
            pass
    except Exception:
        pass
    # ETAPA B nav resumen
    try:
        # nodos visitados
        if nav_policy is not None:
            nav_sum = nav_policy.summary()
            lines.append(f"nodos_visitados: {len(nav_visited_set)}")
            lines.append(f"nodos_visitados_unicos: {nav_sum['nodos_visitados_unicos']}")
            lines.append(f"aristas_bloqueadas: {nav_sum['aristas_bloqueadas']}")
            lines.append(f"replans: {nav_policy.replans + nav_replans}")
            lines.append(f"max_sin_goal: {nav_max_without_goal:.2f}")
            # heading medio
            hm = nav_sum['heading_medio']
            if not hm and nav_heading_samples:
                hm = sum(nav_heading_samples)/len(nav_heading_samples)
            lines.append(f"heading_medio: {hm:.2f}")
        else:
            # fallback para tests sin mesh: reportar 0 pero con campos esperados
            lines.append(f"nodos_visitados: {len(nav_visited_set) if 'nav_visited_set' in locals() else 0}")
            lines.append(f"aristas_bloqueadas: 0")
            lines.append(f"replans: 0")
            lines.append(f"max_sin_goal: 0.00")
            lines.append(f"heading_medio: 0.00")
    except Exception:
        pass
    # P1 nav diagnostics resumen
    try:
        # flush última fase
        try:
            if 'nav_phase_last' in locals() and nav_phase_last is not None:
                dur = clock() - nav_phase_start
                nav_phase_time[nav_phase_last] = nav_phase_time.get(nav_phase_last, 0.0) + dur
        except: pass
        if nav_phase_time:
            lines.append("segundos por nav_phase:")
            for ph, tm in sorted(nav_phase_time.items()):
                lines.append(f"  {ph}: {tm:.1f}s")
        else:
            lines.append("segundos por nav_phase: (sin datos nav)")
        # fracción PATROL con vel>50 usando deltas de lecturas distintas (ignora saltos >300u)
        try:
            # calcular velocidad media con getpos_diagnostics
            total_patrol_time = state_time.get("PATROL", 0.0)
            time_vel_gt50 = 0.0
            # usar getpos_diagnostics para velocidad
            if getpos_diagnostics and len(getpos_diagnostics) >= 2:
                # filtrar PATROL time via log.jsonl? simplificar: usar diagnostics directamente
                # cada par consecutivo con dt>0 y dist<300
                for i in range(1, len(getpos_diagnostics)):
                    d0 = getpos_diagnostics[i-1]; d1 = getpos_diagnostics[i]
                    try:
                        dx = d1['x'] - d0['x']; dy = d1['y'] - d0['y']
                        dist = (dx*dx + dy*dy) ** 0.5
                        dt = float(d1.get('dt', 0) or (d1.get('t',0)-d0.get('t',0)))
                        if dist > 300 or dt <= 0:
                            continue
                        vel = dist / dt if dt>0 else 0
                        if vel > 50:
                            time_vel_gt50 += dt
                    except: continue
                frac = (time_vel_gt50 / total_patrol_time) if total_patrol_time>0 else 0.0
                lines.append(f"fracción PATROL con vel>50: {frac:.2f} ({time_vel_gt50:.1f}/{total_patrol_time:.1f}s)")
            else:
                lines.append(f"fracción PATROL con vel>50: 0.00 (0.0/{total_patrol_time:.1f}s)")
        except Exception as e:
            lines.append(f"fracción PATROL con vel>50: error {e}")
        # tiempo máximo parado con meta activa (desplazamiento <40u en 3s móviles con meta)
        try:
            max_stopped = 0.0
            # calcular desde diagnostics: ventana móvil 3s con dist<40
            if getpos_diagnostics:
                # lista de (t,x,y)
                pts = []
                for d in getpos_diagnostics:
                    try:
                        pts.append((float(d.get('t',0)), float(d['x']), float(d['y'])))
                    except: continue
                pts.sort(key=lambda x: x[0])
                # ventana deslizante
                for i in range(len(pts)):
                    t0, x0, y0 = pts[i]
                    # buscar hasta t0+3
                    for j in range(i+1, len(pts)):
                        tj, xj, yj = pts[j]
                        if tj - t0 > 3.0:
                            break
                        dist = ((xj-x0)**2 + (yj-y0)**2)**0.5
                        if dist < 40:
                            dur = tj - t0
                            if dur > max_stopped:
                                max_stopped = dur
                lines.append(f"tiempo máximo parado con meta: {max_stopped:.1f}s")
            else:
                lines.append(f"tiempo máximo parado con meta: 0.0s")
            # actualizar variable para final stats
            try:
                nav_max_stopped_with_goal = max_stopped
            except: pass
        except Exception:
            lines.append(f"tiempo máximo parado con meta: 0.0s")
        # eventos por tipo
        try:
            if nav_event_counts:
                lines.append("nav_event_counts:")
                for ev, cnt in sorted(nav_event_counts.items()):
                    lines.append(f"  {ev}: {cnt}")
            else:
                lines.append("nav_event_counts: (sin eventos)")
        except: pass
    except Exception as e:
        lines.append(f"nav diagnostics error: {e}")
    lines.append(f"Pausas por ventana: {paused_count} ({paused_time:.1f}s)")
    lines.append(f"Tiempo en DEAD: {dead_time:.1f}s")
    lines.append(f"Frames guardados ENGAGE: {saved_engage}/40 PATROL: {saved_patrol}/10")
    try:
        lines.append(f"Frames save-raw: {save_raw_count}/{save_raw_max}")
    except Exception:
        pass
    try:
        resumen_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    except Exception:
        pass
    # diagnóstico
    try:
        from cs2bot.diagnostics import generate_diagnostics
        generate_diagnostics(output_dir, cfg, summary={"frames": total_frames, "fps": fps_e2e, "state_time": state_time, "stuck_total": stuck_events, "stuck_retries": int(getattr(policy, "stuck_retries", 0)), "max_patrol_stuck_racha": max_patrol_stuck_racha, "e2e_times": e2e_times})
    except Exception as e:
        try:
            print(f"diagnostico error: {e}")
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
        "aim_reason_counts": aim_reason_counts,
        "frames_repetidos": frame_repeated_total,
        "mediana_frame_age_ms": statistics.median(frame_age_values) if frame_age_values else 0.0,
        "stuck_retries": int(getattr(policy, "stuck_retries", 0)),
    }
