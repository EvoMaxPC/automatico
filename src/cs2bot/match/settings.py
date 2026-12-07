"""Modelos de configuración de partida contra bots."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

PRESETS: dict[str, dict] = {
    "dm": {
        "bots": 8,
        "difficulty": 1,
        "cheats": False,
        "freezetime": 2,
        "roundtime_minutes": 10,
        "warmup": False,
        "map_name": "de_dust2",
    },
    "comp": {
        "bots": 9,
        "difficulty": 1,
        "cheats": False,
        "freezetime": 15,
        "roundtime_minutes": 2,
        "warmup": False,
        "map_name": "de_dust2",
    },
    "duel": {
        "bots": 1,
        "difficulty": 1,
        "cheats": False,
        "freezetime": 5,
        "roundtime_minutes": 2,
        "warmup": False,
        "map_name": "de_dust2",
    },
}


class MatchSettings(BaseModel):
    """Configuración de una partida local contra bots."""

    model_config = ConfigDict(extra="forbid")

    preset: Literal["dm", "comp", "duel"]
    map_name: str = Field(default="de_dust2", pattern=r"^[a-z0-9_]+$")
    bots: int = Field(default=8, ge=1, le=20)
    difficulty: int = Field(default=1, ge=0, le=3)
    cheats: bool = False
    freezetime: int = Field(default=2, ge=0)
    roundtime_minutes: int = Field(default=10, ge=1, le=60)
    warmup: bool = False

    @model_validator(mode="before")
    @classmethod
    def _apply_preset_defaults(cls, data):  # type: ignore[no-untyped-def]
        """Inyecta defaults del preset si faltan campos."""
        if not isinstance(data, dict):
            return data
        preset = data.get("preset")
        if preset not in PRESETS:
            # Dejar que pydantic valide el Literal y lance error claro
            return data
        defaults = PRESETS[preset]
        # Solo rellenar si el campo no está presente
        for key, value in defaults.items():
            if key not in data:
                data[key] = value
            elif key == "preset":
                continue
        # Pero si preset es dm/comp/duel y el usuario no dio bots/freezetime/roundtime,
        # debemos usar el default del preset, no el default estático de la clase.
        # Como los Fields ya tienen defaults estáticos (dm), necesitamos sobreescribir
        # cuando el preset no es dm y el campo no fue provisto explícitamente.
        # La forma de saber si fue provisto es ver si está en data; si no está,
        # ya lo rellenamos. Si sí está, lo respetamos.
        # Para los casos donde el usuario creó MatchSettings(preset="comp") sin
        # pasar bots, data no contenía bots, así que lo rellenamos con 9 (correcto).
        return data

    @field_validator("map_name")
    @classmethod
    def _validate_map_name(cls, v: str) -> str:
        # El pattern ya valida, pero damos mensaje claro si vacío
        if not v:
            raise ValueError("map_name no puede estar vacío")
        return v


def build_settings(preset: str, **overrides) -> MatchSettings:
    """Construye MatchSettings ignorando overrides con valor None."""
    filtered = {k: v for k, v in overrides.items() if v is not None}
    data = {"preset": preset, **filtered}
    return MatchSettings.model_validate(data)
