"""Estado del agente desde GSI (Bloque A)."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

from cs2bot.gsi.models import GameState

logger = logging.getLogger(__name__)


@dataclass
class AgentState:
    alive: bool
    health: int | None
    ammo_clip: int | None
    ammo_reserve: int | None
    weapon_name: str | None
    round_phase: str | None
    is_stale: bool
    has_gsi: bool
    received_at: float | None


class GSIStateManager:
    """Gestiona último estado GSI, stale y ausencia."""

    def __init__(self, stale_after_s: float = 15.0, clock=time.monotonic):
        self.stale_after_s = stale_after_s
        self._clock = clock
        self._last_state: GameState | None = None
        self._last_received_t: float | None = None
        self._warned_stale = False

    def update(self, gs: GameState | None):
        """Llamar cuando llega un nuevo paquete."""
        if gs is not None:
            self._last_state = gs
            self._last_received_t = self._clock()
            self._warned_stale = False

    def get(self) -> AgentState:
        """Deriva AgentState desde último GSI (o default si no hay)."""
        now = self._clock()
        if self._last_state is None:
            logger.warning("GSI: aún no hay paquetes, asumiendo alive=True")
            return AgentState(
                alive=True,
                health=None,
                ammo_clip=None,
                ammo_reserve=None,
                weapon_name=None,
                round_phase=None,
                is_stale=False,
                has_gsi=False,
                received_at=None,
            )
        # stale?
        is_stale = False
        if self._last_received_t is not None:
            if (now - self._last_received_t) > self.stale_after_s:
                is_stale = True
                if not self._warned_stale:
                    logger.warning("GSI stale (>%.0fs sin paquetes), usando último estado conocido", self.stale_after_s)
                    self._warned_stale = True
        gs = self._last_state
        # alive: health>0 ; si health None asumimos True (no muerto)
        health = None
        alive = True
        if gs.player is not None and gs.player.state is not None:
            health = gs.player.state.health
            if health is not None:
                alive = health > 0
        # ammo_clip: del arma activa, si no hay buscar cualquier arma con ammo_clip
        ammo_clip = None
        ammo_reserve = None
        weapon_name = None
        aw = gs.active_weapon
        if aw is not None:
            ammo_clip = aw.ammo_clip
            ammo_reserve = aw.ammo_reserve
            weapon_name = aw.name
        else:
            # fallback: si no hay activa, tomar primera con ammo_clip
            if gs.player and gs.player.weapons:
                for w in gs.player.weapons.values():
                    if w.ammo_clip is not None:
                        ammo_clip = w.ammo_clip
                        ammo_reserve = w.ammo_reserve
                        weapon_name = w.name
                        break
        round_phase = None
        if gs.round is not None:
            round_phase = gs.round.phase
        elif gs.map is not None:
            round_phase = gs.map.phase
        return AgentState(
            alive=alive,
            health=health,
            ammo_clip=ammo_clip,
            ammo_reserve=ammo_reserve,
            weapon_name=weapon_name,
            round_phase=round_phase,
            is_stale=is_stale,
            has_gsi=True,
            received_at=self._last_received_t,
        )
