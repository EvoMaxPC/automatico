"""Máquina de estados del agente (Bloque A)."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from enum import Enum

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


class Policy:
    """Política por reglas con estados explícitos."""

    def __init__(
        self,
        agent_cfg,
        keys_cfg,
        rng: random.Random | None = None,
        clock=time.monotonic,
    ):
        self.cfg = agent_cfg
        self.keys_cfg = keys_cfg
        self.rng = rng or random.Random(0)
        self.clock = clock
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
        # para atasco maniobra
        self.stuck_maneuver_until: float | None = None
        self.stuck_turn_counts: int = 0
        # ACQUIRE timeout/cooldown
        self.ignored_unconfirmed: dict[int, float] = {}
        self.acquire_timeouts: int = 0
        # atasco por movimiento (nuevo: time-based)
        self._stuck_low_since: float | None = None  # cuando motion quedó bajo umbral con forward y sin giro
        self._patrol_straight_start: float | None = None  # inicio racha PATROL forward sin giro
        self._last_action_forward: bool = False
        self._last_action_mouse_dx: int = 0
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
            return Action(state=self.state.value, target_id=None)

        # Si estaba DEAD y ahora vivo, volver a PATROL
        if self.state == StateName.DEAD and agent_state.alive:
            self._transition(StateName.PATROL)

        # RELOAD handling
        if self.state == StateName.RELOAD:
            if self.reload_until and now < self.reload_until:
                return Action(reload=True, state=self.state.value)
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
                return Action(reload=True, state=self.state.value)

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
                act_s = Action(mouse_dx=mouse_dx, state=self.state.value, target_id=self.last_target.id if self.last_target else None)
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
            # fuego
            can_fire = should_fire(target.det, self.cfg.crosshair_xy, self.cfg.aim_height_frac, self.cfg.fire_tolerance_frac, self.cfg.fire_min_tolerance_px)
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
                    act_a = Action(state=self.state.value, target_id=self.last_target.id)
                    self._last_action_forward = act_a.forward
                    self._last_action_mouse_dx = act_a.mouse_dx
                    return act_a
            else:
                self._transition(StateName.ACQUIRE)
                self.last_target = filtered_unconfirmed[0]
                act_b = Action(state=self.state.value, target_id=self.last_target.id)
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
            return Action(mouse_dx=mouse_dx, state=self.state.value, target_id=self.last_target.id)

        # Detección de atasco (corregida): motion 160x90 con ignore_zones, diff 0.3s
        # + fallback por tiempo recto sin giro
        # Usar nuevos parámetros si existen, sino fallback a patrol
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

        # Resolver motion_score actual
        cur_motion = motion_score
        if cur_motion is None and diff_history is not None and len(diff_history) > 0:
            cur_motion = float(diff_history[-1])

        # Criterio principal: PATROL forward + sin giro + motion bajo umbral durante stuck_time
        if self.state == StateName.PATROL:
            # usar forward del último paso (si no hay, asumir PATROL default forward True)
            last_forward = getattr(self, "_last_action_forward", True)
            # si no hay historial previo, asumir que estábamos en forward si estamos en PATROL
            if last_forward is None:
                last_forward = True
            is_forward = last_forward  # próximo act será forward, pero chequeamos historial

            # movimiento bajo umbral?
            is_low_motion = cur_motion is not None and cur_motion < thresh
            had_turn = had_recent_turn

            if is_forward and not had_turn and is_low_motion:
                if self._stuck_low_since is None:
                    self._stuck_low_since = now
                elif now - self._stuck_low_since >= stuck_time:
                    # atasco confirmado por motion
                    self._stuck_low_since = None
                    self._patrol_straight_start = None
                    self.stuck_total += 1
                    self.stuck_by_motion += 1
                    turn = self.rng.randint(self.cfg.patrol.stuck_turn_counts_min, self.cfg.patrol.stuck_turn_counts_max)
                    turn = turn * self.rng.choice([-1, 1])
                    act_stuck = Action(
                        backward=True,
                        mouse_dx=turn,
                        jump=self.rng.random() < 0.5,
                        state="STUCK_MANEUVER",
                        stuck_reason="motion",
                    )
                    self._last_action_forward = act_stuck.forward
                    self._last_action_mouse_dx = act_stuck.mouse_dx
                    return act_stuck
            else:
                # movimiento o giro resetea acumulación
                self._stuck_low_since = None

            # Fallback: PATROL recto > patrol_max_straight_s sin ningún giro
            if is_forward:
                if self._patrol_straight_start is None:
                    self._patrol_straight_start = now
                # si hubo giro, reiniciar
                if had_turn:
                    self._patrol_straight_start = now
                elif now - self._patrol_straight_start > max_straight:
                    self._patrol_straight_start = now
                    self._stuck_low_since = None
                    self.stuck_total += 1
                    self.stuck_by_time += 1
                    turn = self.rng.randint(self.cfg.patrol.stuck_turn_counts_min, self.cfg.patrol.stuck_turn_counts_max)
                    turn = turn * self.rng.choice([-1, 1])
                    act_time = Action(
                        backward=True,
                        mouse_dx=turn,
                        jump=self.rng.random() < 0.5,
                        state="STUCK_MANEUVER",
                        stuck_reason="time",
                    )
                    self._last_action_forward = act_time.forward
                    self._last_action_mouse_dx = act_time.mouse_dx
                    return act_time
            else:
                self._patrol_straight_start = None


        # PATROL default
        self._transition(StateName.PATROL) if self.state not in (StateName.PATROL, StateName.ENGAGE, StateName.SEARCH, StateName.ACQUIRE, StateName.RELOAD, StateName.DEAD) else None
        # mantener forward
        act = Action(forward=True, state=self.state.value)
        # turn cada intervalo
        if now - self.last_turn_t >= self.next_turn_interval:
            act.mouse_dx = self._rand_yaw()
            # clamp
            act.mouse_dx = max(-self.cfg.max_step_counts, min(self.cfg.max_step_counts, act.mouse_dx))
            self.last_turn_t = now
            self.next_turn_interval = self._rand_turn_interval()
            if act.mouse_dx != 0:
                self.last_move_t = frame_t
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
