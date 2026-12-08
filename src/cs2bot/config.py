"""Carga y validación de la configuración del experimento (config.yaml)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

# Raíz del repositorio: config.py vive en src/cs2bot/.
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


class GameConfig(BaseModel):
    """Datos de identificación del proceso y la ventana de CS2."""

    model_config = ConfigDict(frozen=True)

    process_name: str = Field(min_length=1)
    window_title: str = Field(min_length=1)


class GsiConfig(BaseModel):
    """Parámetros del servidor HTTP local de Game State Integration."""

    model_config = ConfigDict(frozen=True)

    host: str = Field(default="127.0.0.1", min_length=1)
    # 0 = el sistema operativo elige un puerto libre (útil en tests).
    port: int = Field(default=3000, ge=0, le=65535)
    auth_token: str = Field(min_length=1)


class CaptureConfig(BaseModel):
    """Parámetros de captura de pantalla."""

    model_config = ConfigDict(frozen=True)

    monitor: int = Field(default=1, ge=1)
    width: int = Field(default=1280, gt=0)
    height: int = Field(default=720, gt=0)
    target_fps: int = Field(default=30, gt=0)


class InputConfig(BaseModel):
    """Parámetros de los inputs simulados."""

    model_config = ConfigDict(frozen=True)

    emergency_key: str = Field(default="f10", min_length=1)


class KeysConfig(BaseModel):
    """Mapeo de acciones a nombres de teclas (debe existir en SCANCODES)."""

    model_config = ConfigDict(frozen=True)

    forward: str = Field(default="w", min_length=1)
    back: str = Field(default="s", min_length=1)
    left: str = Field(default="a", min_length=1)
    right: str = Field(default="d", min_length=1)
    jump: str = Field(default="space", min_length=1)
    crouch: str = Field(default="ctrl", min_length=1)
    walk: str = Field(default="shift", min_length=1)
    reload: str = Field(default="r", min_length=1)
    use: str = Field(default="e", min_length=1)

    @classmethod
    def _validate_key(cls, v: str) -> str:
        from cs2bot.control.keys import SCANCODES

        key = v.strip().lower()
        if key not in SCANCODES:
            valid = ", ".join(sorted(SCANCODES))
            raise ValueError(f"Tecla desconocida '{v}'. Válidas: {valid}")
        return key

    @field_validator("forward", "back", "left", "right", "jump", "crouch", "walk", "reload", "use", mode="after")
    @classmethod
    def _check_valid_scancode(cls, v: str) -> str:
        return cls._validate_key(v)


class ExperimentConfig(BaseModel):
    """Parámetros del experimento (dónde se guardan los resultados)."""

    model_config = ConfigDict(frozen=True)

    output_dir: str = Field(default="runs", min_length=1)


class AppConfig(BaseModel):
    """Configuración completa, validada."""

    model_config = ConfigDict(frozen=True)

    game: GameConfig
    gsi: GsiConfig
    capture: CaptureConfig
    input: InputConfig
    keys: KeysConfig = Field(default_factory=KeysConfig)
    experiment: ExperimentConfig


class ConfigError(Exception):
    """La configuración no se pudo leer o no es válida."""


def load_config(path: Path | str | None = None) -> AppConfig:
    """Carga y valida config.yaml.

    Si no se indica ``path``, se usa ``config/config.yaml`` del repositorio.
    Lanza ``ConfigError`` si el archivo no existe, no es YAML válido o no
    cumple el esquema.
    """
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    try:
        raw = config_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"No se pudo leer la configuración: {config_path}") from exc

    try:
        data: Any = yaml.safe_load(raw)
    except yaml.YAMLError as exc:
        raise ConfigError(f"YAML inválido en {config_path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ConfigError(f"La configuración debe ser un objeto YAML: {config_path}")

    try:
        return AppConfig.model_validate(data)
    except ValueError as exc:  # incluye ValidationError de pydantic
        raise ConfigError(f"Configuración inválida en {config_path}:\n{exc}") from exc
