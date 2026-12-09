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
    stuck_reason: str | None = None  # "motion" | "time" | None
    is_large_turn: bool = False  # si True, runner debe hacer sub-pasos ≤60 cada ~10ms
    fire_reason: str | None = None  # diagnóstico disparo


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
        """Helper para convertir grados a counts usando FOV y capture_width."""
        try:
            from cs2bot.agent.aim import deg_to_counts
            cpx = getattr(self.cfg, "counts_per_px_x", None)
            fov = getattr(self.cfg, "fov_h_deg", 106.0)
            return deg_to_counts(deg, fov, self._capture_width, cpx)
        except Exception:
            return int(round(deg * 10))  # fallback grueso

    def _counts_to_deg(self, counts: int) -> float:
        try:
            from cs2bot.agent.aim import counts_to_deg
            cpx = getattr(self.cfg, "counts_per_px_x", None)
            fov = getattr(self.cfg, "fov_h_deg", 106.0)
            return counts_to_deg(counts, fov, self._capture_width, cpx)
        except Exception:
            return float(counts) / 10.0

    def _start_stuck_maneuver(self, reason: str) -> None:
        """Inicia secuencia retreat(0.4s) -> turn(90-180°) -> advance(0.4s) con timeout 2.5s."""
        now = self.clock()
        self._stuck_seq_active = True
        self._stuck_seq_start = now
        self._stuck_phase = "retreat"
        self._stuck_phase_start = now
        # elegir ángulo aleatorio
        try:
            dmin = int(getattr(self.cfg, "stuck_turn_deg_min", 90))
            dmax = int(getattr(self.cfg, "stuck_turn_deg_max", 180))
        except Exception:
            dmin, dmax = 90, 180
        deg = float(self.rng.randint(dmin, dmax))
        # signo aleatorio
        if self.rng.choice([True, False]):
            deg = -deg
        self._stuck_turn_deg = deg
        counts = self._deg_to_counts(abs(deg))
        # fallback si counts_per_px no calibrado (None) => usar counts clásicos
        if counts == 0:
            try:
                c = self.rng.randint(self.cfg.patrol.stuck_turn_counts_min, self.cfg.patrol.stuck_turn_counts_max)
                counts = c
            except Exception:
                counts = 400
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
            self.state = new_state
            self.state_enter_t = self.clock()
            if new_state == StateName.SEARCH:
                self.search_until = self.clock() + 1.5
            if new_state == StateName.RELOAD:
                self.reload_until = self.clock() + 2.0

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

        # DEAD
        if not agent_state.alive:
            # soltar todo
            self._transition(StateName.DEAD)
            return Action(state=self.state.value, target_id=None, fire_reason="no_target")

        # Si estaba DEAD y ahora vivo, volver a PATROL
        if self.state == StateName.DEAD and agent_state.alive:
            self._transition(StateName.PATROL)

        # RELOAD handling
        if self.state == StateName.RELOAD:
            if self.reload_until and now < self.reload_until:
                return Action(reload=True, state=self.state.value, fire_reason="reloading")
            else:
                self.reload_until = None
                self._transition(StateName.PATROL)

        # Check reload condition: ammo_clip ==0 y no hay blanco cercano confirmado
        # fix: ammo_clip=None (GSI viejo/faltante) no debe disparar reload ni romper
        if agent_state.ammo_clip is not None and agent_state.ammo_clip == 0:
            # si no hay blanco confirmado, ir a RELOAD
            if not confirmed_tracks:
                self._transition(StateName.RELOAD)
                self.reload_until = now + 2.0
                return Action(reload=True, state=self.state.value, fire_reason="reloading")

        # SEARCH timeout
        if self.state == StateName.SEARCH:
            if self.search_until and now >= self.search_until:
                self._transition(StateName.PATROL)
            else:
                # girar hacia lado donde se vio por última vez
                # search_dir basado en último error
                mouse_dx = self.search_dir * 100  # giro suave
                # clamp
                mouse_dx = max(-self.cfg.max_step_counts, min(self.cfg.max_step_counts, mouse_dx))
                act_s = Action(mouse_dx=mouse_dx, state=self.state.value, target_id=self.last_target.id if self.last_target else None, fire_reason="no_target")
                self._last_action_forward = act_s.forward
                self._last_action_mouse_dx = act_s.mouse_dx
                return act_s

        # ENGAGE
        if target is not None:
            # hay blanco confirmado -> ENGAGE
            self._transition(StateName.ENGAGE)
            self.last_target = target
            # calcular error
            from cs2bot.agent.aim import aim_point, to_counts, should_fire

            aim_x, aim_y = aim_point(target.det, self.cfg.aim_height_frac)
            err_x = aim_x - self.cfg.crosshair_xy[0]
            err_y = aim_y - self.cfg.crosshair_xy[1]
            if latency_block:
                dx, dy = 0, 0
            else:
                dx, dy = to_counts(err_x, err_y, self.cfg)
                if dx != 0 or dy != 0:
                    self.last_move_t = frame_t
            # fuego con diagnóstico fire_reason
            can_fire_tolerance = should_fire(target.det, self.cfg.crosshair_xy, self.cfg.aim_height_frac, self.cfg.fire_tolerance_frac, self.cfg.fire_min_tolerance_px)
            # determinar fire_reason base en policy (sin burst/no_fire, que lo ajusta runner)
            fire_reason = None
            if agent_state.ammo_clip is not None and agent_state.ammo_clip == 0:
                fire_reason = "ammo_empty"
                can_fire = False
            elif agent_state.ammo_clip is None:
                # no bloquear por desconocido: registrar ammo_unknown pero permitir disparo si tolerancia ok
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
            # strafe en ENGAGE: si strafe_while_firing=False y está en tolerancia de disparo, no hacer strafe (counter-strafe para precisión)
            strafe_dir = 0
            allow_strafe = True
            if not getattr(self.cfg, "strafe_while_firing", False) and can_fire:
                allow_strafe = False
            if allow_strafe and now - self.last_engage_strafe_t > 0.4:
                self.engage_strafe_toggle *= -1
                self.last_engage_strafe_t = now
                strafe_dir = self.engage_strafe_toggle
            # mantener forward? En ENGAGE no, strafe leve
            act_engage = Action(
                left=(strafe_dir == -1),
                right=(strafe_dir == 1),
                mouse_dx=dx,
                mouse_dy=dy,
                fire=can_fire,
                fire_reason=fire_reason,
                state=self.state.value,
                target_id=target.id,
            )
            # guardar para diagnóstico de atasco (forward/mouse)
            self._last_action_forward = act_engage.forward
            self._last_action_mouse_dx = act_engage.mouse_dx
            return act_engage

        # ACQUIRE con timeout y cooldown (evita quedarse 27s en pista fija)
        if filtered_unconfirmed:
            if self.state == StateName.ACQUIRE:
                elapsed = now - self.state_enter_t
                if elapsed > self.cfg.acquire_timeout_s:
                    # timeout: volver a PATROL e ignorar pista no confirmada
                    self.acquire_timeouts += 1
                    try:
                        expire = now + self.cfg.acquire_cooldown_s
                        for t in filtered_unconfirmed:
                            self.ignored_unconfirmed[t.id] = expire
                    except Exception:
                        pass
                    self._transition(StateName.PATROL)
                    # caer a lógica PATROL, no retornar ACQUIRE
                else:
                    self.last_target = filtered_unconfirmed[0]
                    act_a = Action(state=self.state.value, target_id=self.last_target.id, fire_reason="no_target")
                    self._last_action_forward = act_a.forward
                    self._last_action_mouse_dx = act_a.mouse_dx
                    return act_a
            else:
                self._transition(StateName.ACQUIRE)
                self.last_target = filtered_unconfirmed[0]
                act_b = Action(state=self.state.value, target_id=self.last_target.id, fire_reason="no_target")
                self._last_action_forward = act_b.forward
                self._last_action_mouse_dx = act_b.mouse_dx
                return act_b

        # Si veníamos de ENGAGE y perdimos target -> SEARCH
        if self.state == StateName.ENGAGE and target is None and self.last_target is not None:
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
            return Action(mouse_dx=mouse_dx, state=self.state.value, target_id=self.last_target.id, fire_reason="no_target")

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
                        act_turn = Action(backward=False, mouse_dx=turn_counts, is_large_turn=True, state="STUCK_MANEUVER", stuck_reason=getattr(self, "_stuck_seq_reason", "motion"), fire_reason="no_target")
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
                        # secuencia completa
                        self._stuck_seq_active = False
                        self._stuck_phase = None
                        self._transition(StateName.PATROL)
                        # caer a PATROL normal
                else:
                    # fase desconocida, terminar
                    self._stuck_seq_active = False
                    self._transition(StateName.PATROL)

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

        # Criterio principal: PATROL forward + sin giro + motion bajo umbral durante stuck_time
        if self.state == StateName.PATROL:
            # usar forward del último paso (si no hay, asumir PATROL default forward True)
            last_forward = getattr(self, "_last_action_forward", True)
            if last_forward is None:
                last_forward = True
            is_forward = last_forward

            is_low_motion = cur_motion is not None and cur_motion < thresh
            had_turn = had_recent_turn

            if is_forward and not had_turn and is_low_motion:
                if self._stuck_low_since is None:
                    self._stuck_low_since = now
                elif now - self._stuck_low_since >= stuck_time:
                    # atasco confirmado por motion -> iniciar secuencia
                    self._stuck_low_since = None
                    self._patrol_straight_start = None
                    self._start_stuck_maneuver("motion")
                    # retornar primer fase (retreat) inmediatamente
                    act_init = Action(backward=True, state="STUCK_MANEUVER", stuck_reason="motion", fire_reason="no_target")
                    self._last_action_forward = act_init.forward
                    self._last_action_mouse_dx = act_init.mouse_dx
                    return act_init
            else:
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


        # PATROL default
        self._transition(StateName.PATROL) if self.state not in (StateName.PATROL, StateName.ENGAGE, StateName.SEARCH, StateName.ACQUIRE, StateName.RELOAD, StateName.DEAD) else None
        # mantener forward
        act = Action(forward=True, state=self.state.value, fire_reason="no_target")
        # turn cada intervalo
        if now - self.last_turn_t >= self.next_turn_interval:
            raw_yaw = self._rand_yaw()
            # Si el giro es grande, marcar para sub-pasos y no clampear a max_step_counts
            # En su lugar, lo hará el runner con is_large_turn
            # Pero para no depender de max_step_counts, si raw_yaw es grande (>step), lo marcamos
            try:
                step_max = int(getattr(self.cfg, "stuck_turn_step_counts", 60))
            except Exception:
                step_max = 60
            if abs(raw_yaw) > step_max:
                act.mouse_dx = raw_yaw
                act.is_large_turn = True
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
