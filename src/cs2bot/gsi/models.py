"""Modelos pydantic tolerantes para los payloads de GSI de CS2.

CS2 no envía todas las secciones en todos los estados (menús, muerte,
espectador, etc.), así que todos los campos son opcionales y los campos
desconocidos se ignoran.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

logger = logging.getLogger(__name__)


class GSIModel(BaseModel):
    """Base tolerante: ignora secciones/campos desconocidos."""

    model_config = ConfigDict(extra="ignore")


class PlayerState(GSIModel):
    """Estado instantáneo del jugador (vida, chaleco, dinero, ...)."""

    health: int | None = None
    armor: int | None = None
    money: int | None = None
    flashed: int | None = None
    burning: int | None = None
    round_kills: int | None = None


class Weapon(GSIModel):
    """Arma del inventario del jugador."""

    name: str | None = None
    type: str | None = None
    ammo_clip: int | None = None
    ammo_reserve: int | None = None
    state: str | None = None


class Player(GSIModel):
    """Jugador observado: identidad, equipo, estado y armas."""

    steamid: str | None = None
    name: str | None = None
    team: str | None = None
    activity: str | None = None
    state: PlayerState | None = None
    weapons: dict[str, Weapon] = Field(default_factory=dict)
    match_stats: dict[str, Any] = Field(default_factory=dict)
    position: list[float] | None = Field(default=None)  # [x,y,z] tolerante (string or list)
    forward: list[float] | None = Field(default=None)   # [x,y,z] vector dirección

    @property
    def yaw_deg(self) -> float | None:
        """Yaw = atan2(forward.y, forward.x) en grados, None si falta."""
        try:
            if self.forward and len(self.forward) >= 2:
                import math
                x = float(self.forward[0])
                y = float(self.forward[1])
                return math.degrees(math.atan2(y, x))
        except Exception:
            pass
        return None

    @classmethod
    def _parse_pos(cls, v):
        if v is None:
            return None
        if isinstance(v, str):
            try:
                parts = [p.strip() for p in v.split(",")]
                return [float(p) for p in parts if p]
            except Exception:
                return None
        if isinstance(v, (list, tuple)):
            try:
                return [float(x) for x in v]
            except Exception:
                return None
        return None

    def __init__(self, **data):
        # tolerante: convertir string position/forward a lista
        if "position" in data:
            data["position"] = self._parse_pos(data["position"])
        if "forward" in data:
            data["forward"] = self._parse_pos(data["forward"])
        super().__init__(**data)


class TeamInfo(GSIModel):
    """Información de un equipo (marcador y nombre)."""

    score: int | None = None
    name: str | None = None


class MapInfo(GSIModel):
    """Información del mapa y del marcador."""

    name: str | None = None
    phase: str | None = None
    round: int | None = None
    team_ct: TeamInfo | None = None
    team_t: TeamInfo | None = None


class RoundInfo(GSIModel):
    """Estado de la ronda actual."""

    phase: str | None = None
    win_team: str | None = None


class GameState(GSIModel):
    """Estado completo recibido por GSI en un instante."""

    provider: dict[str, Any] | None = None
    map: MapInfo | None = None
    round: RoundInfo | None = None
    player: Player | None = None
    auth: dict[str, Any] | None = None
    received_at: float = Field(default_factory=time.time)

    @property
    def active_weapon(self) -> Weapon | None:
        """Arma con ``state == "active"``, o ``None`` si no hay."""
        if self.player is None:
            return None
        for weapon in self.player.weapons.values():
            if weapon.state == "active":
                return weapon
        return None


def parse_gamestate(payload: dict[str, Any]) -> GameState:
    """Convierte un payload JSON de GSI en un ``GameState``.

    Tolera secciones faltantes o desconocidas: los campos ausentes quedan en
    ``None`` (o dict vacío). ``received_at`` se fija al momento de la llamada.
    Si los tipos son incompatibles, registra un warning y devuelve un estado
    vacío en lugar de lanzar.
    """
    try:
        state = GameState.model_validate(payload)
    except ValidationError as exc:
        logger.warning("Payload GSI con tipos inesperados; se ignora: %s", exc)
        return GameState(received_at=time.time())
    state.received_at = time.time()
    return state
