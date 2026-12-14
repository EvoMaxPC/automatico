"""Máquina de estados del agente (Bloque A)."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from enum import Enum

from collections import deque

from cs2bot.agent.state import AgentState
from cs2bot.agent.tracker import Track


class StateName(str, Enum):
    DEAD = "DEAD"
    PATROL = "PATROL"
    ACQUIRE = "ACQUIRE"
    ENGAGE = "ENGAGE"
    SEARCH = "SEARCH"
    RELOAD = "RELOAD"
    STUCK_MANEUVER = "STUCK_MANEUVER"
    REACT = "REACT"


@dataclass
class Action:
    forward: bool = False
    backward: bool = False
    left: bool = False
    right: bool = False
    strafe_dir: int = 0  # -1 left, 1 right, 0 none (para strafe leve)
    jump: bool = False
    crouch: bool = False
    reload: bool = False
    fire: bool = False
    mouse_dx: int = 0
    mouse_dy: int = 0
    # para log
    state: str = ""
    target_id: int | None = None
    stuck_reason: str | None = None  # "motion" | "time" | "pos" | None
    is_large_turn: bool = False
    turn_deg_commanded: float | None = None
    turn_deg_measured: float | None = None
    explore_target_yaw: float | None = None  # si True, runner debe hacer sub-pasos ≤60 cada ~10ms
    fire_reason: str | None = None  # diagnóstico disparo
    aim_reason: str | None = None  # diagnóstico puntería
    det_age_frames: int | None = None
    coasting: bool = False
    lead_dx: float = 0.0
    lead_dy: float = 0.0
    is_far: bool = False
    crouch_far: bool = False
    watchdog_reason: str | None = None


class Policy:
    """Política por reglas con estados explícitos."""

    def __init__(
        self,
        agent_cfg,
        keys_cfg,
        rng: random.Random | None = None,
        clock=time.monotonic,
        capture_width: int | None = None,
    ):
        self.cfg = agent_cfg
        self.keys_cfg = keys_cfg
        self.rng = rng or random.Random(0)
        self.clock = clock
        # ancho captura para conversión deg->counts (FOV)
        self._capture_width = capture_width or 1280
        try:
            # si cfg tiene capture width, usarlo (cuando se pasa AppConfig)
            if hasattr(agent_cfg, "capture_width"):
                self._capture_width = int(agent_cfg.capture_width)
        except Exception:
            pass
        self.state = StateName.PATROL
        self.state_enter_t = self.clock()
        self.last_turn_t = self.clock()
        self.next_turn_interval = self._rand_turn_interval()
        self.last_strafe_t = self.clock()
        self.next_strafe_interval = self._rand_strafe_interval()
        self.strafe_toggle = 1
        self.search_until: float | None = None
        self.search_dir: int = 1  # 1 derecha, -1 izquierda
        self.reload_until: float | None = None
        self.last_move_t: float | None = None
        self.last_target: Track | None = None
        self.engage_strafe_toggle = 1
        self.last_engage_strafe_t = self.clock()
        # para atasco maniobra (viejo, mantenido por compat)
        self.stuck_maneuver_until: float | None = None
        self.stuck_turn_counts: int = 0
        # ACQUIRE timeout/cooldown
        self.ignored_unconfirmed: dict[int, float] = {}
        self.acquire_timeouts: int = 0
        # atasco por movimiento (nuevo: time-based)
        self._stuck_low_since: float | None = None  # cuando motion quedó bajo umbral con forward y sin giro
        self._patrol_straight_start: float | None = None  # inicio racha PATROL forward sin giro (ahora con ángulo acumulado)
        self._last_action_forward: bool = False
        self._last_action_mouse_dx: int = 0
        # Maniobra de destrabe independiente de FPS: secuencia retreat->turn->advance
        self._stuck_seq_active: bool = False
        self._stuck_seq_start: float | None = None
        self._stuck_phase: str | None = None  # "retreat" | "turn" | "advance"
        self._stuck_phase_start: float | None = None
        self._stuck_turn_deg: float | None = None
        self._stuck_turn_counts: int = 0
        # Historial de giros para straight detection (t, deg)
        self._turn_history: deque[tuple[float, float]] = deque(maxlen=128)

        # contadores separados para experimento
        self.stuck_total: int = 0
        self.stuck_by_motion: int = 0
        self.stuck_by_time: int = 0
        self.stuck_retries: int = 0
        # lazo cerrado ENGAGE
        self._last_aim_move_frame_t: float | None = None
        self._last_aim_move_seq: int | None = None
        # ventana atascó por fracción
        self._stuck_window: deque[tuple[float, float]] = deque(maxlen=256)  # (now, motion_score)
        self._stuck_window_frac_actual: float = 0.0
        # para comparar escena antes/después de destrabe
        self._pre_stuck_frame_hash: str | None = None
        self._pre_stuck_motion: float | None = None
        self._stuck_retry_count: int = 0
        # PUNTO 4-5: posición GSI y exploración
        self._pos_history: list[tuple[float, list[float]]] = []
        self._explore_visits: dict[tuple[int,int], int] = {}
        self._blocked_cells: set[tuple[int,int,int]] = set()  # (cell_x, cell_y, deg_bucket)
        self._stuck_pos_low_since: float | None = None
        self._escalation_count: int = 0
        self._last_gsi_yaw: float | None = None
        self.yaw_est: float = 0.0
        self._last_measured_yaw: float | None = None
        self._failed_headings: list[tuple[float,float]] = []  # (yaw, time)
        self._pending_yaw_target: float | None = None
        self._pending_yaw_measured: float = 0.0
        # BLOQUE2 combate: ammo max por arma, crouch, lead
        self._ammo_max_by_weapon: dict[str,int] = {}
        self._crouching: bool = False
        self._last_engage_t: float | None = None
        # BLOQUE3 REACT/SEARCH/PATROL
        self._last_health: int | None = None
        self._react_cooldown_until: float = 0.0
        self._react_until: float | None = None
        self._react_original_deg: float | None = None
        self._search_side: int = 1
        self._last_patrol_look: float = self.clock()
        self._stuck_last_time: float | None = None
        self._stuck_last_side: int = 1
        self.react_count: int = 0
        self._reload_watch_start: float | None = None

    def _rand_turn_interval(self) -> float:
        lo, hi = self.cfg.patrol.turn_interval_s
        return self.rng.uniform(lo, hi)

    def _rand_strafe_interval(self) -> float:
        lo, hi = self.cfg.patrol.strafe_interval_s
        return self.rng.uniform(lo, hi)

    def _rand_yaw(self) -> int:
        sweep = self.cfg.patrol.yaw_sweep_counts
        return self.rng.randint(-sweep, sweep)

    def _deg_to_counts(self, deg: float) -> int:
        """ÚNICA conversión yaw delta -> counts (navegación) con signo real dx=-deg*cpd.
        Evidencia: dx positivo baja yaw, 2400 counts =>66° =>36.4 cpd (log 20261213_225318).
        Prohibido duplicar fórmula; toda navegación debe pasar por aquí o por yaw.counts_for_yaw_delta."""
        from cs2bot.nav.yaw import counts_for_yaw_delta
        cpx = getattr(self.cfg, "counts_per_px_x", None)
        if cpx is None:
            # intentar resolver desde config.yaml / calibration.json si Policy fue creada con AgentConfig() default
            try:
                from cs2bot.agent.calibration import resolve_counts_per_px as _rc
                cpx2,_ = _rc(self.cfg)
                if cpx2 is not None:
                    cpx = cpx2
                else:
                    # último fallback: leer config.yaml directamente (tests usan AgentConfig() sin counts)
                    from cs2bot.config import load_config as _lc
                    c = _lc()
                    cpx = c.agent.counts_per_px_x
            except Exception:
                pass
        if cpx is None:
            raise RuntimeError(f"counts_per_px_x es None: falta calibración; config.yaml debe tener counts_per_px_x/y (actual {cpx})")
        fov = getattr(self.cfg, "fov_h_deg", 106.0)
        import math
        f_px = (self._capture_width / 2.0) / math.tan(math.radians(fov / 2.0))
        px_per_deg = f_px * math.pi / 180.0
        cpd = float(cpx) * px_per_deg
        return counts_for_yaw_delta(deg, cpd)

    def _counts_to_deg(self, counts: int) -> float:
        try:
            from cs2bot.agent.aim import counts_to_deg
            cpx = getattr(self.cfg, "counts_per_px_x", None)
            fov = getattr(self.cfg, "fov_h_deg", 106.0)
            return counts_to_deg(counts, fov, self._capture_width, cpx)
        except Exception:
            return float(counts) / 10.0

    def _is_heading_blocked(self, yaw_deg: float, now: float) -> bool:
        """True si yaw está a <45° de alguno de últimos 3 fallos dentro de explore_memory_s."""
        try:
            mem = float(getattr(self.cfg, "explore_memory_s", 30.0))
        except Exception:
            mem=30.0
        try:
            self._failed_headings = [(y,t) for y,t in self._failed_headings if (now - t) < mem]
        except Exception:
            pass
        last3 = self._failed_headings[-3:] if len(self._failed_headings)>=3 else self._failed_headings
        for fy,_ in last3:
            diff = abs(((yaw_deg - fy + 180) % 360) - 180)
            if diff < 45.0:
                return True
        return False

    def _remember_failed_heading(self, yaw_deg: float, now: float):
        try:
            self._failed_headings.append((float(yaw_deg), float(now)))
            if len(self._failed_headings)>20:
                self._failed_headings = self._failed_headings[-20:]
        except Exception:
            pass

    def _start_stuck_maneuver(self, reason: str) -> None:
        """Inicia secuencia retreat(0.4s) -> turn(90-180°) -> advance(0.4s) con timeout 2.5s."""
        now = self.clock()
        self._stuck_seq_active = True
        self._stuck_seq_start = now
        self._stuck_phase = "retreat"
        self._stuck_phase_start = now
        # memoria atasco alternar lado si repetido <10s
        try:
            if getattr(self.cfg, 'look_around_enabled', True):
                pass
        except Exception:
            pass
        # elegir ángulo aleatorio
        try:
            dmin = int(getattr(self.cfg, "stuck_turn_deg_min", 90))
            dmax = int(getattr(self.cfg, "stuck_turn_deg_max", 180))
        except Exception:
            dmin, dmax = 90, 180
        deg = float(self.rng.randint(dmin, dmax))
        # alternar lado si último atasco <10s
        try:
            if self._stuck_last_time is not None and (now - self._stuck_last_time) < 10.0:
                deg = abs(deg) * (-self._stuck_last_side)
            else:
                if self.rng.choice([True, False]):
                    deg = -deg
        except Exception:
            if self.rng.choice([True, False]):
                deg = -deg
        # guardar memoria
        try:
            self._stuck_last_time = now
            self._stuck_last_side = 1 if deg>0 else -1
        except Exception:
            pass
        # evitar rumbos fallidos: si bloqueado, probar lado opuesto o ±30° offset hasta 5 intentos
        try:
            for _ in range(5):
                if not self._is_heading_blocked(self.yaw_est + deg, now):
                    break
                deg = -deg if abs(deg)>30 else deg+60
        except Exception:
            pass
        self._stuck_turn_deg = deg
        counts = self._deg_to_counts(abs(deg))
        if counts == 0:
            raise RuntimeError("deg_to_counts devolvió 0: revisar FOV/capture_width/counts_per_px")
        # para lazo cerrado visión: pendiente
        try:
            self._pending_yaw_target = float(deg)
            self._pending_yaw_measured = 0.0
        except Exception:
            pass
        # recordar fallo para exploración
        try:
            self._remember_failed_heading(float(self.yaw_est), now)
        except Exception:
            pass
        self._stuck_turn_counts = counts
        if deg < 0:
            self._stuck_turn_counts = -self._stuck_turn_counts
        # contadores
        self.stuck_total += 1
        if reason == "time":
            self.stuck_by_time += 1
        else:
            self.stuck_by_motion += 1
        # guardar reason para Action
        self._stuck_seq_reason = reason
        # registrar que hubo un giro grande futuro (para straight detection, no contar como recto)
        # no agregar aún a historial, se agregará cuando se ejecute turn

    def _update_turn_history(self, mouse_dx: int, now: float):
        """Registra giro para cálculo de straight_max_turn_deg."""
        if mouse_dx == 0:
            return
        try:
            deg = abs(self._counts_to_deg(mouse_dx))
            self._turn_history.append((now, deg))
        except Exception:
            pass

    def _accumulated_turn_deg(self, now: float) -> float:
        """Suma de giros absolutos en ventana patrol_max_straight_s."""
        try:
            win = float(getattr(self.cfg, "patrol_max_straight_s", 8.0))
        except Exception:
            win = 8.0
        cutoff = now - win
        total = 0.0
        for t, d in self._turn_history:
            if t >= cutoff:
                total += d
        return total

    def _transition(self, new_state: StateName):
        if new_state != self.state:
            old_state = self.state
            # soltar crouch si cambiamos fuera de ENGAGE
            try:
                if new_state != StateName.ENGAGE and self._crouching:
                    self._crouching = False
            except Exception:
                pass
            self.state = new_state
            self.state_enter_t = self.clock()
            if new_state == StateName.SEARCH:
                self.search_until = self.clock() + 1.5
            if new_state == StateName.RELOAD:
                self.reload_until = self.clock() + 2.0
                if self._reload_watch_start is None:
                    self._reload_watch_start = self.clock()
            elif old_state == StateName.RELOAD and new_state == StateName.PATROL:
                # no reset inmediato: mantener ventana para watchdog continuo
                pass
            else:
                try:
                    if hasattr(self, "_reload_watch_start"):
                        self._reload_watch_start = None
                except Exception:
                    pass

    def update(
        self,
        agent_state: AgentState,
        confirmed_tracks: list[Track],
        unconfirmed_tracks: list[Track],
        target: Track | None,
        frame_t: float,
        diff_metric: float | None = None,
        diff_history: list[float] | None = None,
        motion_score: float | None = None,
        motion_time_s: float | None = None,
        frame_seq: int | None = None,
        frame_repeated: bool = False,
        det_age_frames: int | None = None,
        coasting: bool | None = None,
        frame_hash: str | None = None,
        gsi_pos: list[float] | None = None,
        gsi_yaw: float | None = None,
        vision_yaw_deg: float | None = None,
        vision_confidence: float | None = None,
    ) -> Action:
        now = self.clock()
        # resolver motion_score (prioridad: param explícito, luego último de diff_history, luego diff_metric)
        if motion_score is None:
            if diff_history is not None and len(diff_history) > 0:
                try:
                    motion_score = float(diff_history[-1])
                except Exception:
                    motion_score = None
            elif diff_metric is not None:
                motion_score = float(diff_metric)
        # por compatibilidad, si diff_history viene, lo mantenemos para logs fuera
        # limpiar cooldowns expirados
        try:
            self.ignored_unconfirmed = {tid: exp for tid, exp in self.ignored_unconfirmed.items() if exp > now}
        except Exception:
            self.ignored_unconfirmed = {}
        # filtrar pistas ignoradas por timeout
        filtered_unconfirmed = [t for t in unconfirmed_tracks if t.id not in self.ignored_unconfirmed]
        # latencia comp: si last_move_t y frame_t < last_move_t + latency, bloquear aim
        latency_block = False
        if self.last_move_t is not None:
            if frame_t < self.last_move_t + (self.cfg.latency_comp_ms / 1000.0):
                latency_block = True
        # determinar si hubo giro de cámara significativo en último paso
        # usamos _last_action_mouse_dx guardado del frame anterior
        had_recent_turn = abs(getattr(self, "_last_action_mouse_dx", 0)) > 5

        # PUNTO 4: historial posición GSI
        if gsi_pos is not None and len(gsi_pos) >= 2:
            try:
                self._pos_history.append((now, list(gsi_pos[:3])))
                win = float(getattr(self.cfg, "stuck_pos_window_s", 1.0))
                cutoff = now - win
                while self._pos_history and self._pos_history[0][0] < cutoff:
                    self._pos_history.pop(0)
                cell_units = int(getattr(self.cfg, "explore_cell_units", 128))
                cx = int(gsi_pos[0] // cell_units)
                cy = int(gsi_pos[1] // cell_units)
                self._explore_visits[(cx, cy)] = self._explore_visits.get((cx, cy), 0) + 1
            except Exception:
                pass
        if gsi_yaw is not None:
            self._last_gsi_yaw = gsi_yaw
        # 2a: integrar giro medido por visión
        if vision_yaw_deg is not None and vision_confidence is not None and vision_confidence >= 0.3:
            self.yaw_est += vision_yaw_deg
            self._last_measured_yaw = vision_yaw_deg
            if self._pending_yaw_target is not None:
                self._pending_yaw_measured += vision_yaw_deg
        else:
            self._last_measured_yaw = None

        # soltar crouch si ya no estamos en ENGAGE o no hay blanco (asegura siempre)
        try:
            if self._crouching:
                # si no estamos en ENGAGE o no hay target, soltar
                if self.state != StateName.ENGAGE or target is None:
                    self._crouching = False
        except Exception:
            pass
        # DEAD
        if not agent_state.alive:
            # soltar todo
            try:
                self._crouching = False
            except Exception:
                pass
            self._transition(StateName.DEAD)
            return Action(state=self.state.value, target_id=None, fire_reason="no_target")

        # Si estaba DEAD y ahora vivo, volver a PATROL
        if self.state == StateName.DEAD and agent_state.alive:
            self._transition(StateName.PATROL)

        # Watchdog general config state_max_no_target_s 3.0: ACQUIRE/SEARCH/REACT/RELOAD sin objetivo > tiempo => PATROL
        try:
            wmax = float(getattr(self.cfg, "state_max_no_target_s", 3.0))
            rmax = float(getattr(self.cfg, "reload_max_s", 3.0))
            watch_state = self.state.value if self.state else ""
            if watch_state in ("ACQUIRE", "SEARCH", "REACT", "RELOAD"):
                # para RELOAD usar watch_start continuo, para otros state_enter_t
                if watch_state=="RELOAD":
                    start_w = getattr(self, "_reload_watch_start", None)
                    elapsed_w = (now - start_w) if start_w is not None else (now - self.state_enter_t)
                else:
                    elapsed_w = now - self.state_enter_t
                has_target = (target is not None) or (len(confirmed_tracks)>0)
                reload_valid = False
                if watch_state=="RELOAD":
                    try:
                        start_w = getattr(self, "_reload_watch_start", None)
                        if start_w is None:
                            start_w = self.state_enter_t
                        if agent_state.ammo_clip is not None and agent_state.ammo_clip==0:
                            if (now - start_w) < rmax:
                                reload_valid=True
                    except Exception:
                        pass
                if not has_target and not reload_valid and elapsed_w > wmax:
                    self.watchdog_count = getattr(self, "watchdog_count", {})
                    if not isinstance(self.watchdog_count, dict):
                        self.watchdog_count={}
                    self.watchdog_count[watch_state] = self.watchdog_count.get(watch_state,0)+1
                    self._transition(StateName.PATROL)
                    act_wd = Action(forward=True, state=self.state.value, fire_reason="no_target", aim_reason="no_target", watchdog_reason=f"{watch_state}_timeout")
                    self._last_action_forward = act_wd.forward
                    self._last_action_mouse_dx = act_wd.mouse_dx
                    return act_wd
        except Exception:
            pass
        # RELOAD handling
        if self.state == StateName.RELOAD:
            if self.reload_until and now < self.reload_until:
                return Action(reload=True, state=self.state.value, fire_reason="reloading")
            else:
                self.reload_until = None
                self._transition(StateName.PATROL)

        # actualizar max ammo por arma para recarga proactiva
        try:
            wname = getattr(agent_state, 'weapon_name', None) or getattr(agent_state, 'weapon', None)
            ammo = getattr(agent_state, 'ammo_clip', None)
            if wname and ammo is not None:
                cur_max = self._ammo_max_by_weapon.get(wname, 0)
                if ammo > cur_max:
                    self._ammo_max_by_weapon[wname]=int(ammo)
                # recarga proactiva si ammo <= frac*max
                try:
                    frac = float(getattr(self.cfg, 'reload_below_frac', 0.25))
                    maxv = self._ammo_max_by_weapon.get(wname)
                    if maxv and maxv>0 and ammo <= frac*maxv and ammo is not None:
                        if not target and not confirmed_tracks:
                            self._transition(StateName.RELOAD)
                            self.reload_until = now + 2.0
                            return Action(reload=True, state=self.state.value, fire_reason="reloading")
                except Exception:
                    pass
        except Exception:
            pass
        # REACT por daño: si health baja
        try:
            if getattr(self.cfg, 'react_enabled', True):
                health = getattr(agent_state, 'health', None)
                if health is not None and self._last_health is not None:
                    if health < self._last_health and now >= self._react_cooldown_until:
                        # daño detectado
                        self.react_count += 1
                        self._transition(StateName.REACT)
                        self._react_until = now + float(getattr(self.cfg,'react_max_s',2.0))
                        self._react_cooldown_until = now + float(getattr(self.cfg,'react_cooldown_s',3.0))
                        # REACT: giro 180 deg sub-pasos
                        deg = 180.0
                        counts = self._deg_to_counts(deg)
                        if counts==0:
                            counts=400
                        # alternar lado si último atasco <10s? usar memoria atasco
                        try:
                            if self._stuck_last_time and (now - self._stuck_last_time) < 10.0:
                                counts = -counts
                        except Exception:
                            pass
                        self._react_original_deg = deg
                        act_react = Action(mouse_dx=counts, is_large_turn=True, state=self.state.value, fire_reason="no_target")
                        self._last_health = health
                        self._last_action_forward = act_react.forward
                        self._last_action_mouse_dx = act_react.mouse_dx
                        return act_react
                if health is not None:
                    self._last_health = health
        except Exception:
            pass
        # manejo estado REACT timeout
        try:
            if self.state == StateName.REACT:
                if self._react_until and now < self._react_until:
                    # seguir girando? ya giramos, esperar
                    return Action(state=self.state.value, fire_reason="no_target")
                else:
                    self._transition(StateName.SEARCH)
                    self.search_until = now + float(getattr(self.cfg,'search_max_s',2.5))
                    # SEARCH barrido ±60 lado err_x o aleatorio
                    try:
                        side = getattr(self,'_search_side',1)
                        deg = float(getattr(self.cfg,'search_sweep_deg',60))
                        counts = self._deg_to_counts(deg)
                        act_s = Action(mouse_dx=counts*side, is_large_turn=True, state=self.state.value, fire_reason="no_target", aim_reason="aim")
                        self._last_action_forward=act_s.forward
                        self._last_action_mouse_dx=act_s.mouse_dx
                        return act_s
                    except Exception:
                        pass
        except Exception:
            pass
        # Check reload condition: ammo_clip ==0 y no hay blanco cercano confirmado
        # fix: ammo_clip=None (GSI viejo/faltante) no debe disparar reload ni romper
        if agent_state.ammo_clip is not None and agent_state.ammo_clip == 0:
            # si no hay blanco confirmado, ir a RELOAD
            if not confirmed_tracks:
                self._transition(StateName.RELOAD)
                self.reload_until = now + 2.0
                return Action(reload=True, state=self.state.value, fire_reason="reloading")

        # ENGAGE — lazo cerrado (tiene prioridad sobre SEARCH para salir rápido si reaparece blanco)
        if target is not None:
            # resolver det_age_frames / coasting si no vienen del runner
            _det_age = det_age_frames
            if _det_age is None:
                try:
                    _det_age = int(getattr(target, "misses", 0))
                except Exception:
                    _det_age = 0
            _coasting = coasting
            if _coasting is None:
                _coasting = _det_age is not None and _det_age > 0
            # si coasting: no mover y no disparar (stale_track)
            if _coasting:
                self._transition(StateName.ENGAGE)
                self.last_target = target
                act_coast = Action(
                    mouse_dx=0,
                    mouse_dy=0,
                    fire=False,
                    fire_reason="stale_track",
                    aim_reason="coasting",
                    state=self.state.value,
                    target_id=target.id,
                    det_age_frames=_det_age,
                    coasting=True,
                )
                self._last_action_forward = act_coast.forward
                self._last_action_mouse_dx = act_coast.mouse_dx
                return act_coast
            # frame repetido: no recalcular
            if frame_repeated:
                self._transition(StateName.ENGAGE)
                self.last_target = target
                act_rep = Action(
                    mouse_dx=0,
                    mouse_dy=0,
                    fire=False,
                    fire_reason="stale_track",
                    aim_reason="waiting_settle",
                    state=self.state.value,
                    target_id=target.id,
                    det_age_frames=_det_age,
                    coasting=False,
                )
                self._last_action_forward = act_rep.forward
                self._last_action_mouse_dx = act_rep.mouse_dx
                return act_rep
            # waiting_settle: esperar frame capturado después de movimiento + settle_ms
            try:
                settle_ms = int(getattr(self.cfg, "aim_settle_ms", 80))
            except Exception:
                settle_ms = 80
            if self._last_aim_move_frame_t is not None and frame_t is not None:
                # si el frame actual es el mismo que causó el último movimiento, esperar
                # y si no ha pasado settle_ms desde ese frame, esperar
                try:
                    if frame_t - self._last_aim_move_frame_t < (settle_ms / 1000.0):
                        self._transition(StateName.ENGAGE)
                        self.last_target = target
                        act_wait = Action(
                            mouse_dx=0,
                            mouse_dy=0,
                            fire=False,
                            fire_reason="stale_track" if settle_ms > 0 else "no_target",
                            aim_reason="waiting_settle",
                            state=self.state.value,
                            target_id=target.id,
                            det_age_frames=_det_age,
                            coasting=False,
                        )
                        # no actualizar last_aim, mantener
                        self._last_action_forward = act_wait.forward
                        self._last_action_mouse_dx = act_wait.mouse_dx
                        return act_wait
                except Exception:
                    pass
            # hay blanco confirmado -> ENGAGE normal
            self._transition(StateName.ENGAGE)
            self.last_target = target
            self._last_engage_t = now
            # calcular error con predicción lead
            from cs2bot.agent.aim import aim_point, should_fire

            aim_x, aim_y = aim_point(target.det, self.cfg.aim_height_frac)
            # lead predicción
            lead_dx=lead_dy=0.0
            try:
                if getattr(self.cfg,'lead_enabled',True) and _det_age==0:
                    settle_ms = int(getattr(self.cfg,'aim_settle_ms',80))
                    lat_ms = float(getattr(self.cfg,'latency_comp_ms',30))
                    dt = (lat_ms+settle_ms)/1000.0
                    vx = float(getattr(target,'vel_x',0.0))
                    vy = float(getattr(target,'vel_y',0.0))
                    lead_dx = vx * dt
                    lead_dy = vy * dt
                    max_lead = float(getattr(self.cfg,'lead_max_px',80))
                    # clamp
                    mag = (lead_dx**2+lead_dy**2)**0.5
                    if mag > max_lead and mag>0:
                        scale = max_lead/mag
                        lead_dx*=scale; lead_dy*=scale
                    aim_x += lead_dx
                    aim_y += lead_dy
            except Exception:
                pass
            err_x = aim_x - self.cfg.crosshair_xy[0]
            err_y = aim_y - self.cfg.crosshair_xy[1]
            # determinar aim_reason y movimiento sin recorte ciego
            dx = dy = 0
            aim_reason = "aim"
            if latency_block:
                aim_reason = "waiting_settle"
                dx, dy = 0, 0
            else:
                # deadzone
                try:
                    dz = int(self.cfg.aim_deadzone_px)
                except Exception:
                    dz = 2
                if abs(err_x) < dz and abs(err_y) < dz:
                    dx, dy = 0, 0
                    aim_reason = "deadzone"
                else:
                    # calcular raw counts para detectar clip
                    try:
                        cpx = getattr(self.cfg, "counts_per_px_x", None)
                        cpy = getattr(self.cfg, "counts_per_px_y", None)
                        gain = float(getattr(self.cfg, "aim_gain", 0.6))
                        max_step = int(getattr(self.cfg, "max_step_counts", 400))
                    except Exception:
                        cpx = cpy = None
                        gain = 0.6
                        max_step = 400
                    raw_dx = err_x * (cpx if cpx is not None else 0) * gain if cpx is not None else 0
                    raw_dy = err_y * (cpy if cpy is not None else 0) * gain if cpy is not None else 0
                    # usar helper to_counts para clamp real
                    from cs2bot.agent.aim import to_counts as _to_counts
                    dx, dy = _to_counts(err_x, err_y, self.cfg)
                    if dx != 0 or dy != 0:
                        # si raw excedía max_step, es clip
                        if abs(raw_dx) > max_step or abs(raw_dy) > max_step:
                            aim_reason = "max_step_clipped"
                        else:
                            aim_reason = "aim"
                        self.last_move_t = frame_t
                        # registrar para settle: guardar frame_t que disparó movimiento
                        try:
                            self._last_aim_move_frame_t = float(frame_t) if frame_t is not None else now
                            if frame_seq is not None:
                                self._last_aim_move_seq = int(frame_seq)
                        except Exception:
                            self._last_aim_move_frame_t = now
                    else:
                        # dx 0 pero no deadzone => deadzone ya manejado, sino es aim sin movimiento (pequeño?)
                        if abs(err_x) < dz and abs(err_y) < dz:
                            aim_reason = "deadzone"
                        else:
                            aim_reason = "aim"
            # determinar si es far por ancho caja
            is_far=False
            try:
                far_thr=int(getattr(self.cfg,'far_box_w_px',28))
                if target.det.width < far_thr:
                    is_far=True
            except Exception:
                pass
            # fuego con diagnóstico fire_reason (incluye tolerancia boost para far)
            boost=0
            try:
                if is_far:
                    boost=int(getattr(self.cfg,'far_tolerance_boost_px',4))
            except Exception:
                pass
            # calcular tolerancia con boost
            # should_fire con min_tolerance+boost si far
            try:
                min_tol = int(getattr(self.cfg,'fire_min_tolerance_px',6))
                if is_far:
                    min_tol += boost
            except Exception:
                min_tol=6+boost
            can_fire_tolerance = should_fire(target.det, self.cfg.crosshair_xy, self.cfg.aim_height_frac, self.cfg.fire_tolerance_frac, min_tol)
            # para far, usar tap: si firing, no usar burst continuo? mantenemos burst pero documentamos far
            fire_reason = None
            if agent_state.ammo_clip is not None and agent_state.ammo_clip == 0:
                fire_reason = "ammo_empty"
                can_fire = False
            elif agent_state.ammo_clip is None:
                if can_fire_tolerance:
                    fire_reason = "ammo_unknown"
                    can_fire = True
                else:
                    fire_reason = "out_of_tolerance"
                    can_fire = False
            elif not can_fire_tolerance:
                fire_reason = "out_of_tolerance"
                can_fire = False
            else:
                fire_reason = "fire"
                can_fire = True
                if is_far:
                    # far se considera tap, pero igual dispara
                    pass
            # si estamos en waiting_settle o deadzone, no disparar con stale? pero spec dice solo coasting no dispara
            # mantener can_fire según tolerancia; si aim_reason waiting_settle, no disparar por precaución
            if aim_reason == "waiting_settle":
                # no disparar mientras espera settle
                can_fire = False
                if fire_reason == "fire":
                    fire_reason = "stale_track"
            # crouch far: agacharse si lejos y flag
            crouch_flag=False
            try:
                if getattr(self.cfg,'crouch_far_enabled',False) and is_far:
                    crouch_flag=True
                    self._crouching=True
            except Exception:
                pass
            # si salimos de ENGAGE luego se suelta en siguiente update, pero aquí forzamos crouch
            # strafe en ENGAGE
            strafe_dir = 0
            allow_strafe = True
            if not getattr(self.cfg, "strafe_while_firing", False) and can_fire:
                allow_strafe = False
            if allow_strafe and now - self.last_engage_strafe_t > 0.4:
                self.engage_strafe_toggle *= -1
                self.last_engage_strafe_t = now
                strafe_dir = self.engage_strafe_toggle
            act_engage = Action(
                left=(strafe_dir == -1),
                right=(strafe_dir == 1),
                crouch=crouch_flag,
                mouse_dx=dx,
                mouse_dy=dy,
                fire=can_fire,
                fire_reason=fire_reason,
                aim_reason=aim_reason,
                state=self.state.value,
                target_id=target.id,
                det_age_frames=_det_age,
                coasting=False,
                lead_dx=lead_dx,
                lead_dy=lead_dy,
                is_far=is_far,
                crouch_far=crouch_flag,
            )
            self._last_action_forward = act_engage.forward
            self._last_action_mouse_dx = act_engage.mouse_dx
            return act_engage

        # SEARCH barrido ±60 lado err_x luego PATROL
        if self.state == StateName.SEARCH:
            if self.search_until and now >= self.search_until:
                self._transition(StateName.PATROL)
            else:
                try:
                    sweep_deg=float(getattr(self.cfg,'search_sweep_deg',60))
                    cnt=self._deg_to_counts(sweep_deg)
                    if cnt==0:
                        cnt=100
                except Exception:
                    cnt=100
                mouse_dx = self.search_dir * cnt
                # si grande usar large_turn para no recorte
                is_large = abs(mouse_dx) > 60
                act_s = Action(mouse_dx=mouse_dx, is_large_turn=is_large, state=self.state.value, target_id=self.last_target.id if self.last_target else None, fire_reason="no_target", aim_reason="aim")
                self._last_action_forward = act_s.forward
                self._last_action_mouse_dx = act_s.mouse_dx
                return act_s

        # ACQUIRE con timeout y cooldown (evita quedarse 27s en pista fija)
        # FIX ACQUIRE timeout: independiente de detecciones, reloj monotónico
        if self.state == StateName.ACQUIRE:
            elapsed = now - self.state_enter_t
            if elapsed > float(getattr(self.cfg, "acquire_timeout_s", 1.0)):
                self.acquire_timeouts += 1
                try:
                    expire = now + float(getattr(self.cfg, "acquire_cooldown_s", 3.0))
                    # ignorar las pistas que nos llevaron a ACQUIRE (las que estén aún en filtered)
                    for trk in filtered_unconfirmed:
                        self.ignored_unconfirmed[trk.id] = expire
                    # también si no hay filtered (caso 53s bug), ignorar last_target
                    if not filtered_unconfirmed and self.last_target is not None:
                        self.ignored_unconfirmed[self.last_target.id] = expire
                except Exception:
                    pass
                self._transition(StateName.PATROL)
                # restaurar W al salir: PATROL lo activará, aseguramos que no queden teclas colgadas
                # no retornar, caer a watchdog/PATROL
            else:
                # aún dentro de timeout, si hay pistas mantener ACQUIRE, sino quedarse pero sin movimiento
                if filtered_unconfirmed:
                    self.last_target = filtered_unconfirmed[0]
                    act_a = Action(state=self.state.value, target_id=self.last_target.id, fire_reason="no_target", aim_reason="no_target")
                    self._last_action_forward = act_a.forward
                    self._last_action_mouse_dx = act_a.mouse_dx
                    return act_a
                else:
                    # sin detecciones pero dentro de timeout: permanecer ACQUIRE sin mover mouse (no aim fantasma)
                    act_hold = Action(state=self.state.value, target_id=self.last_target.id if self.last_target else None, fire_reason="no_target", aim_reason="no_target")
                    self._last_action_forward = act_hold.forward
                    self._last_action_mouse_dx = act_hold.mouse_dx
                    return act_hold
        elif filtered_unconfirmed:
            self._transition(StateName.ACQUIRE)
            self.last_target = filtered_unconfirmed[0]
            act_b = Action(state=self.state.value, target_id=self.last_target.id, fire_reason="no_target", aim_reason="no_target")
            self._last_action_forward = act_b.forward
            self._last_action_mouse_dx = act_b.mouse_dx
            return act_b

        # Si veníamos de ENGAGE y perdimos target -> SEARCH
        if self.state == StateName.ENGAGE and target is None and self.last_target is not None:
            # soltar crouch al salir de ENGAGE
            try:
                self._crouching = False
            except Exception:
                pass
            # determinar lado por último error
            from cs2bot.agent.aim import aim_point

            try:
                aim_x, _ = aim_point(self.last_target.det, self.cfg.aim_height_frac)
                err_x = aim_x - self.cfg.crosshair_xy[0]
                self.search_dir = 1 if err_x > 0 else -1
            except Exception:
                self.search_dir = self.rng.choice([-1, 1])
            self._transition(StateName.SEARCH)
            self.search_until = now + 1.5
            mouse_dx = self.search_dir * 80
            return Action(mouse_dx=mouse_dx, state=self.state.value, target_id=self.last_target.id, fire_reason="no_target", crouch=False)

        # Manejo de secuencia de destrabe independiente de FPS: si está activa, continuar
        if getattr(self, "_stuck_seq_active", False):
            # timeout global
            try:
                max_s = float(getattr(self.cfg, "stuck_maneuver_max_s", 2.5))
            except Exception:
                max_s = 2.5
            if self._stuck_seq_start is not None and (now - self._stuck_seq_start) >= max_s:
                # timeout -> terminar maniobra
                self._stuck_seq_active = False
                self._stuck_phase = None
                self._transition(StateName.PATROL)
                # caer a PATROL normal
            else:
                # manejar fases
                if self._stuck_phase == "retreat":
                    try:
                        retreat_s = float(getattr(self.cfg, "stuck_retreat_s", 0.4))
                    except Exception:
                        retreat_s = 0.4
                    if self._stuck_phase_start is not None and (now - self._stuck_phase_start) < retreat_s:
                        act_ret = Action(backward=True, state="STUCK_MANEUVER", stuck_reason=getattr(self, "_stuck_seq_reason", "motion"), fire_reason="no_target")
                        self._last_action_forward = act_ret.forward
                        self._last_action_mouse_dx = act_ret.mouse_dx
                        return act_ret
                    else:
                        # pasar a turn
                        self._stuck_phase = "turn"
                        self._stuck_phase_start = now
                        # retornar giro grande
                        turn_counts = getattr(self, "_stuck_turn_counts", 0)
                        act_turn = Action(backward=False, mouse_dx=turn_counts, is_large_turn=True, state="STUCK_MANEUVER", stuck_reason=getattr(self, "_stuck_seq_reason", "motion"), fire_reason="no_target", turn_deg_commanded=float(getattr(self, "_stuck_turn_deg", 0) or 0), turn_deg_measured=float(self._pending_yaw_measured) if self._pending_yaw_measured else None)
                        self._last_action_forward = act_turn.forward
                        self._last_action_mouse_dx = act_turn.mouse_dx
                        # registrar en historial para straight detection (giro grande no cuenta como recto)
                        try:
                            self._update_turn_history(turn_counts, now)
                        except Exception:
                            pass
                        return act_turn
                elif self._stuck_phase == "turn":
                    # en siguiente frame después de haber enviado turn, pasar a advance
                    # el runner habrá bloqueado el tiempo del giro, así que ahora avanzamos
                    self._stuck_phase = "advance"
                    self._stuck_phase_start = now
                    try:
                        adv_s = float(getattr(self.cfg, "stuck_advance_s", 0.4))
                    except Exception:
                        adv_s = 0.4
                    # si advance es >0, retornar forward
                    act_adv = Action(forward=True, state="STUCK_MANEUVER", stuck_reason=getattr(self, "_stuck_seq_reason", "motion"), fire_reason="no_target")
                    self._last_action_forward = act_adv.forward
                    self._last_action_mouse_dx = act_adv.mouse_dx
                    return act_adv
                elif self._stuck_phase == "advance":
                    try:
                        adv_s = float(getattr(self.cfg, "stuck_advance_s", 0.4))
                    except Exception:
                        adv_s = 0.4
                    if self._stuck_phase_start is not None and (now - self._stuck_phase_start) < adv_s:
                        act_adv2 = Action(forward=True, state="STUCK_MANEUVER", stuck_reason=getattr(self, "_stuck_seq_reason", "motion"), fire_reason="no_target")
                        self._last_action_forward = act_adv2.forward
                        self._last_action_mouse_dx = act_adv2.mouse_dx
                        return act_adv2
                    else:
                        # secuencia completa: verificar si pared sigue igual (reintento)
                        try:
                            max_retries = int(getattr(self.cfg, "stuck_max_retries", 2))
                        except Exception:
                            max_retries = 2
                        should_retry = False
                        try:
                            if self._stuck_retry_count < max_retries and frame_hash is not None and self._pre_stuck_frame_hash is not None:
                                # si hash igual y motion sigue bajo, es misma pared
                                cur_motion_tmp = motion_score
                                if cur_motion_tmp is None and diff_history and len(diff_history) > 0:
                                    cur_motion_tmp = float(diff_history[-1])
                                thresh_tmp = float(getattr(self.cfg, "stuck_motion_thresh", self.cfg.patrol.stuck_diff_threshold))
                                if frame_hash == self._pre_stuck_frame_hash and cur_motion_tmp is not None and cur_motion_tmp < thresh_tmp:
                                    should_retry = True
                        except Exception:
                            pass
                        if should_retry:
                            self._stuck_retry_count += 1
                            self.stuck_retries += 1
                            # actualizar pre hash para siguiente comparación
                            self._pre_stuck_frame_hash = frame_hash
                            # iniciar nuevo giro con otro ángulo
                            # reutilizar _start_stuck_maneuver pero mantener reason
                            reason = getattr(self, "_stuck_seq_reason", "motion")
                            self._start_stuck_maneuver(reason)
                            # _start ya reseteó retry_count? No, mantener
                            # restaurar retry_count tras _start (que no lo toca)
                            # pero _start reinicia fase retreat, volver a emitir retreat
                            act_retry = Action(backward=True, state="STUCK_MANEUVER", stuck_reason=reason, fire_reason="no_target")
                            self._last_action_forward = act_retry.forward
                            self._last_action_mouse_dx = act_retry.mouse_dx
                            return act_retry
                        # no retry: terminar
                        self._stuck_seq_active = False
                        self._stuck_phase = None
                        self._pre_stuck_frame_hash = None
                        self._stuck_retry_count = 0
                        self._transition(StateName.PATROL)
                        # caer a PATROL normal
                else:
                    # fase desconocida, terminar
                    self._stuck_seq_active = False
                    self._transition(StateName.PATROL)

        # PUNTO 4: atasco por posición GSI (prioridad sobre motion_score)
        try:
            gsi_pos = kwargs.get('gsi_pos') if 'kwargs' in locals() or 'kwargs' in t else None
        except Exception:
            gsi_pos = None
        # Intentar obtener de argumentos explícitos si existen
        try:
            # si el caller pasó gsi_pos como kwarg, estará en locals
            if 'gsi_pos' not in locals():
                gsi_pos = None
        except Exception:
            pass
        # Detección por posición
        # Detección de atasco (corregida): motion 160x90 con ignore_zones, diff 0.3s
        # + fallback por tiempo recto con ángulo acumulado
        try:
            thresh = getattr(self.cfg, "stuck_motion_thresh", self.cfg.patrol.stuck_diff_threshold)
        except Exception:
            thresh = 2.5
        try:
            stuck_time = getattr(self.cfg, "stuck_time_s", 1.5)
        except Exception:
            stuck_time = 1.5
        try:
            max_straight = getattr(self.cfg, "patrol_max_straight_s", 8.0)
        except Exception:
            max_straight = 8.0
        try:
            straight_max_deg = float(getattr(self.cfg, "straight_max_turn_deg", 30.0))
        except Exception:
            straight_max_deg = 30.0

        # Resolver motion_score actual
        cur_motion = motion_score
        if cur_motion is None and diff_history is not None and len(diff_history) > 0:
            cur_motion = float(diff_history[-1])
        # Actualizar ventana de atasco por fracción
        try:
            self._stuck_window.append((now, cur_motion))
        except Exception:
            pass
        try:
            # podar ventana por stuck_time_s
            cutoff = now - float(stuck_time)
            while self._stuck_window and self._stuck_window[0][0] < cutoff:
                self._stuck_window.popleft()
        except Exception:
            pass
        # calcular fracción de frames bajos en ventana
        try:
            total_win = len(self._stuck_window)
            if total_win >= 5:
                low_cnt = sum(1 for _, ms in self._stuck_window if ms is not None and ms < thresh)
                frac_actual = low_cnt / total_win if total_win > 0 else 0.0
            else:
                # no hay suficientes frames, no computar fracción válida
                low_cnt = 0
                frac_actual = 0.0
            self._stuck_window_frac_actual = float(frac_actual)
        except Exception:
            self._stuck_window_frac_actual = 0.0
            total_win = 0
            low_cnt = 0
            frac_actual = 0.0
        try:
            stuck_window_frac = float(getattr(self.cfg, "stuck_window_frac", 0.8))
        except Exception:
            stuck_window_frac = 0.8

        # PUNTO 4: chequeo por posición GSI primero (opcional, desactivado por defecto)
        pos_stuck = False
        try:
            if getattr(self.cfg, "gsi_position_enabled", False) and self.state == StateName.PATROL and getattr(self, "_last_action_forward", True) and len(self._pos_history) >= 2:
                xs = [pos[0] for _, pos in self._pos_history]
                ys = [pos[1] for _, pos in self._pos_history]
                # desplazamiento horizontal
                dx = max(xs) - min(xs) if xs else 0
                dy = max(ys) - min(ys) if ys else 0
                disp = (dx*dx + dy*dy) ** 0.5
                min_units = float(getattr(self.cfg, "stuck_pos_min_units", 20.0))
                if disp < min_units:
                    pos_stuck = True
        except Exception:
            pos_stuck = False

        # Criterio principal: PATROL forward + sin giro grande + fracción ventana >= thresh
        if self.state == StateName.PATROL:
            # si hay atasco por posición, priorizar
            if pos_stuck:
                self._stuck_low_since = None
                self._patrol_straight_start = None
                if frame_hash is not None:
                    self._pre_stuck_frame_hash = frame_hash
                    self._pre_stuck_motion = cur_motion
                    self._stuck_retry_count = 0
                self._start_stuck_maneuver("pos")
                act_init = Action(backward=True, state="STUCK_MANEUVER", stuck_reason="pos", fire_reason="no_target", aim_reason=None)
                self._last_action_forward = act_init.forward
                self._last_action_mouse_dx = act_init.mouse_dx
                return act_init
            last_forward = getattr(self, "_last_action_forward", True)
            if last_forward is None:
                last_forward = True
            is_forward = last_forward
            had_turn = had_recent_turn
            # verificar si hubo giro grande reciente en ventana stuck_time_s (para no declarar atasco tras giro)
            had_large_turn_recent = False
            try:
                cutoff_large = now - float(stuck_time)
                for t, deg in self._turn_history:
                    if t >= cutoff_large and abs(deg) > 10.0:  # >10° considerado grande para atascó por ventana
                        had_large_turn_recent = True
                        break
            except Exception:
                pass
            # condición ventana: al menos 5 frames, fracción >= stuck_window_frac, forward y sin giro grande
            if is_forward and not had_turn and not had_large_turn_recent and total_win >= 5 and frac_actual >= stuck_window_frac:
                # atasco por ventana
                self._stuck_low_since = None
                self._patrol_straight_start = None
                # guardar escena previa si tenemos hash
                if frame_hash is not None:
                    self._pre_stuck_frame_hash = frame_hash
                    self._pre_stuck_motion = cur_motion
                    self._stuck_retry_count = 0
                self._start_stuck_maneuver("motion")
                act_init = Action(backward=True, state="STUCK_MANEUVER", stuck_reason="motion", fire_reason="no_target", aim_reason=None)
                self._last_action_forward = act_init.forward
                self._last_action_mouse_dx = act_init.mouse_dx
                return act_init
            # fallback: si no cumple ventana pero cur_motion es bajo, mantener _stuck_low_since para compat? No, reemplaza continuo
            # limpiar _stuck_low_since
            if not (is_forward and not had_turn and cur_motion is not None and cur_motion < thresh):
                self._stuck_low_since = None

            # Fallback: PATROL recto > patrol_max_straight_s con ángulo acumulado < straight_max_turn_deg
            if is_forward:
                if self._patrol_straight_start is None:
                    self._patrol_straight_start = now
                # calcular giros acumulados en ventana
                try:
                    acc_deg = self._accumulated_turn_deg(now)
                except Exception:
                    acc_deg = 1000.0  # si falla, asumir que sí hubo giro
                is_straight = acc_deg < straight_max_deg
                if not is_straight:
                    self._patrol_straight_start = now
                elif now - self._patrol_straight_start > max_straight:
                    self._patrol_straight_start = now
                    self._stuck_low_since = None
                    self._start_stuck_maneuver("time")
                    act_init2 = Action(backward=True, state="STUCK_MANEUVER", stuck_reason="time", fire_reason="no_target")
                    self._last_action_forward = act_init2.forward
                    self._last_action_mouse_dx = act_init2.mouse_dx
                    return act_init2
            else:
                self._patrol_straight_start = None


        # soltar crouch si salimos de ENGAGE
        try:
            if self._crouching and self.state != StateName.ENGAGE:
                self._crouching=False
        except Exception:
            pass
        # PATROL look around cada 6s
        try:
            if getattr(self.cfg,'look_around_enabled',True) and self.state==StateName.PATROL:
                interval=float(getattr(self.cfg,'look_around_every_s',6.0))
                if (now - self._last_patrol_look) >= interval:
                    sweep_deg=float(getattr(self.cfg,'look_around_sweep_deg',40))
                    counts=self._deg_to_counts(sweep_deg)
                    # alternar lado
                    side = 1 if getattr(self,'_look_side',1)==1 else -1
                    self._look_side = -side
                    self._last_patrol_look=now
                    # si toca girar, hacerlo como large_turn si grande
                    act_look=Action(forward=True, mouse_dx=counts*side, is_large_turn=(abs(counts)>60), state=self.state.value, fire_reason="no_target", aim_reason="aim")
                    try:
                        self._update_turn_history(act_look.mouse_dx, now)
                    except Exception:
                        pass
                    self.last_move_t=frame_t
                    self._last_action_forward=act_look.forward
                    self._last_action_mouse_dx=act_look.mouse_dx
                    return act_look
        except Exception:
            pass
        # PATROL default
        self._transition(StateName.PATROL) if self.state not in (StateName.PATROL, StateName.ENGAGE, StateName.SEARCH, StateName.ACQUIRE, StateName.RELOAD, StateName.DEAD, StateName.STUCK_MANEUVER, StateName.REACT) else None
        # mantener forward
        act = Action(forward=True, state=self.state.value, fire_reason="no_target")
        if getattr(self,'_crouching',False):
            act.crouch=True
        # turn cada intervalo
        if now - self.last_turn_t >= self.next_turn_interval:
            # D: giro aleatorio 30-150° cada 3-6s sin repetir rumbos fallidos, no interferir ENGAGE/ACQUIRE/SEARCH/REACT/RELOAD/DEAD (solo PATROL aquí)
            for _ in range(5):
                deg_try = float(self.rng.uniform(30,150)) * self.rng.choice([-1,1])
                if not self._is_heading_blocked(self.yaw_est + deg_try, now):
                    break
            else:
                deg_try = float(self.rng.uniform(30,150)) * self.rng.choice([-1,1])
            raw_yaw = self._deg_to_counts(abs(deg_try))
            if deg_try < 0:
                raw_yaw = -raw_yaw
            if abs(raw_yaw) > 60:
                act.mouse_dx = raw_yaw
                act.is_large_turn = True
                act.turn_deg_commanded = float(deg_try)
                act.turn_deg_measured = float(self._last_measured_yaw) if self._last_measured_yaw is not None else None
                # yaw_est target for explore
                try:
                    act.explore_target_yaw = float(self.yaw_est + deg_try)
                except Exception:
                    pass
            else:
                act.mouse_dx = max(-self.cfg.max_step_counts, min(self.cfg.max_step_counts, raw_yaw))
            self.last_turn_t = now
            self.next_turn_interval = self._rand_turn_interval()
            if act.mouse_dx != 0:
                self.last_move_t = frame_t
                # registrar giro para straight detection
                try:
                    self._update_turn_history(act.mouse_dx, now)
                except Exception:
                    pass
        # strafe ocasional
        if now - self.last_strafe_t >= self.next_strafe_interval:
            self.strafe_toggle *= -1
            act.left = self.strafe_toggle == -1
            act.right = self.strafe_toggle == 1
            self.last_strafe_t = now
            self.next_strafe_interval = self._rand_strafe_interval()
        self._last_action_forward = act.forward
        self._last_action_mouse_dx = act.mouse_dx
        return act
