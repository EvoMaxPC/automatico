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
    ) -> Action:
        now = self.clock()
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
        if agent_state.ammo_clip == 0:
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
                return Action(mouse_dx=mouse_dx, state=self.state.value, target_id=self.last_target.id if self.last_target else None)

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
            # strafe leve alternando cada ~0.5s
            strafe_dir = 0
            if now - self.last_engage_strafe_t > 0.4:
                self.engage_strafe_toggle *= -1
                self.last_engage_strafe_t = now
                strafe_dir = self.engage_strafe_toggle
            # mantener forward? En ENGAGE no, strafe leve
            return Action(
                left=(strafe_dir == -1),
                right=(strafe_dir == 1),
                mouse_dx=dx,
                mouse_dy=dy,
                fire=can_fire,
                state=self.state.value,
                target_id=target.id,
            )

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
                    return Action(state=self.state.value, target_id=self.last_target.id)
            else:
                self._transition(StateName.ACQUIRE)
                self.last_target = filtered_unconfirmed[0]
                return Action(state=self.state.value, target_id=self.last_target.id)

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

        # Atasco check (si forward y diff bajo)
        # Esta lógica la maneja el policy pero diff_history viene de exterior
        # Si detectamos atasco, ejecutar maniobra: back 0.5s + giro 90-180 + jump
        # Aquí generamos acción de maniobra si estamos en PATROL y stuck
        if diff_history is not None and self.state == StateName.PATROL:
            # verificar stuck
            thresh = self.cfg.patrol.stuck_diff_threshold
            need = self.cfg.patrol.stuck_frames
            if len(diff_history) >= need and all(d < thresh for d in diff_history[-need:]):
                # maniobra
                # Elegir giro
                turn = self.rng.randint(self.cfg.patrol.stuck_turn_counts_min, self.cfg.patrol.stuck_turn_counts_max)
                turn = turn * self.rng.choice([-1, 1])
                # reset diff history? No, exterior maneja
                return Action(
                    backward=True,
                    mouse_dx=turn,
                    jump=self.rng.random() < 0.5,
                    state="STUCK_MANEUVER",
                )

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
        return act
