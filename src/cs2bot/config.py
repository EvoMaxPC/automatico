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
    install_path: str | None = Field(default=None, description="Ruta base de CS2 / Steam (opcional, para deploy cfg)")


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


class GetposConfig(BaseModel):
    """Parámetros de lectura getpos vía console.log."""

    model_config = ConfigDict(frozen=True)

    enabled: bool = Field(default=True, description="Leer posición vía console.log getpos")
    log_path: str = Field(default="", description="Ruta a console.log, vacío=autodetectar")
    press_key: str = Field(default="f6", description="Tecla para getpos (solo f6)")
    press_hz: float = Field(default=5.0, ge=0.1, le=30.0)
    poll_hz: float = Field(default=20.0, ge=1.0, le=100.0)
    max_age_s: float = Field(default=2.0, ge=0.1, le=10.0)
    max_speed: float = Field(default=350.0, gt=0)
    guard_timeout_s: float = Field(default=6.0, ge=0.5, le=60.0, description="Segundos de espera guardia percepción antes de abortar")

    @field_validator("press_key", mode="after")
    @classmethod
    def _check_press_key(cls, v: str) -> str:
        if v.lower() != "f6":
            raise ValueError("press_key solo soporta 'f6' (VK_F6 0x75)")
        return v.lower()


class ShowposConfig(BaseModel):
    """Parámetros de lectura showpos (cl_showpos 1).

    ROI en fracciones [x0,y0,x1,y1] del monitor. Para 1920x1080 ROI ~672x151
    cubre pos/ang/vel (y≈274/306/338 x≈2, alto ~24px). Paso char estimado por
    autocorrelación y guardado en char_step (null = auto).
    """

    model_config = ConfigDict(frozen=True)

    enabled: bool = Field(default=False, description="Leer showpos si npz existe")
    roi: list[float] = Field(default=[0.0, 0.236, 0.30, 0.332], description="ROI fraccional [x0,y0,x1,y1] solo pos/ang/vel (ver geometría y≈255-359 x0-575 @1080p, paso 17px alto24 cada32px centros 274/306/338; ancho 576px para 30 chars con negativos ~540px)")
    hz: float = Field(default=5.0, ge=0.1, le=30.0, description="Frecuencia lectura")
    char_step: int | None = Field(default=None, ge=8, le=30, description="Paso fijo px, null=auto")
    template_path: str = Field(default="models/showpos_glyphs.npz", min_length=1)
    pitch_score_thresh: float = Field(default=0.80, ge=0.0, le=1.0, description="Umbral score por celda para pitch valido (formato y rango [-90,90])")
    score_thresh: float = Field(default=0.80, ge=0.0, le=1.0, description="Umbral mínimo score por celda para lectura válida (confianza honesta)")
    pos_x_range: list[float] = Field(default=[-2400.0, 1900.0], description="Rango válido para x")
    pos_y_range: list[float] = Field(default=[-1300.0, 3300.0], description="Rango válido para y")
    pos_z_range: list[float] = Field(default=[-300.0, 400.0], description="Rango válido para z")
    pitch_range: list[float] = Field(default=[-90.0, 90.0])
    yaw_range: list[float] = Field(default=[-180.0, 180.0])
    vel_range: list[float] = Field(default=[0.0, 350.0])
    max_jump_speed: float = Field(default=300.0, gt=0, description="Velocidad máxima u/s para validar salto")
    jump_margin: float = Field(default=100.0, ge=0, description="Margen adicional para salto máximo")

    @field_validator("roi", mode="after")
    @classmethod
    def _check_roi(cls, v: list[float]) -> list[float]:
        if len(v) != 4:
            raise ValueError("roi debe ser [x0,y0,x1,y1]")
        x0, y0, x1, y1 = v
        if not (0 <= x0 <= 1 and 0 <= x1 <= 1 and 0 <= y0 <= 1 and 0 <= y1 <= 1):
            raise ValueError("roi fracciones 0..1")
        if x0 >= x1 or y0 >= y1:
            raise ValueError("roi inválida x0<x1 y0<y1")
        return v


class NavConfig(BaseModel):
    """Configuración de navmesh."""
    model_config = ConfigDict(frozen=True)
    mesh_path: str = Field(default="data/nav/de_dust2.nav")
    eye_height_u: float = Field(default=58.0, ge=0, le=200, description="Altura ojo sobre piso navmesh")
    progress_min_disp_u: float = Field(default=60.0, ge=1, le=500, description="Desplazamiento mínimo en ventana para progreso")
    progress_window_s: float = Field(default=3.0, ge=0.5, le=10.0, description="Ventana para detectar progreso")
    progress_heading_thresh_deg: float = Field(default=20.0, ge=1, le=90, description="Umbral heading para decidir giro vs bloqueo")
    small_component_max_areas: int = Field(default=50, ge=1, le=500, description="Componente pequeña que dispara meta inmediata")
    antivaven_window_s: float = Field(default=20.0, ge=1, le=60, description="Ventana anti vaivén A-B-A")
    turn_settle_s: float = Field(default=0.15, ge=0.0, le=0.5, description="Settle tras comando giro antes de nueva lectura")
    cpd_est_min_factor: float = Field(default=0.25, ge=0.1, le=1.0)
    cpd_est_max_factor: float = Field(default=4.0, ge=1.0, le=10.0)

class ExperimentConfig(BaseModel):
    """Parámetros del experimento (dónde se guardan los resultados)."""

    model_config = ConfigDict(frozen=True)

    output_dir: str = Field(default="runs", min_length=1)


class PatrolConfig(BaseModel):
    """Parámetros de patrullaje (movimiento sin blanco)."""

    model_config = ConfigDict(frozen=True)

    yaw_sweep_counts: int = Field(default=300, ge=1, description="Giro yaw en counts para patrulla")
    turn_interval_s: list[float] = Field(default=[3.0, 6.0], description="Intervalo aleatorio entre giros [min,max] en segundos")
    strafe_duration_s: float = Field(default=0.3, ge=0.0)
    strafe_interval_s: list[float] = Field(default=[2.0, 4.0])
    stuck_diff_threshold: float = Field(default=2.5, ge=0.0, description="Umbral de diferencia media para detectar atasco")
    stuck_frames: int = Field(default=30, ge=1, description="Frames consecutivos bajo umbral para considerar atasco")
    back_duration_s: float = Field(default=0.5, ge=0.0)
    stuck_turn_counts_min: int = Field(default=400, ge=1)
    stuck_turn_counts_max: int = Field(default=800, ge=1)

    @field_validator("turn_interval_s", "strafe_interval_s", mode="after")
    @classmethod
    def _check_interval(cls, v: list[float]) -> list[float]:
        if len(v) != 2:
            raise ValueError("Debe ser [min, max] con 2 valores")
        if v[0] < 0 or v[1] < 0:
            raise ValueError("Intervalo no puede ser negativo")
        if v[0] > v[1]:
            raise ValueError("min no puede ser mayor que max")
        return v


class AgentConfig(BaseModel):
    """Parámetros del agente por reglas (Paso 7)."""

    model_config = ConfigDict(frozen=True)

    crosshair_xy: list[int] = Field(default=[640, 360], description="Posición de la mira en píxeles del frame capturado")
    conf_acquire: float = Field(default=0.45, ge=0.0, le=1.0)
    conf_keep: float = Field(default=0.30, ge=0.0, le=1.0)
    confirm_frames: int = Field(default=2, ge=1)
    lost_frames: int = Field(default=6, ge=1)
    nms_iou: float = Field(default=0.5, ge=0.0, le=1.0)
    contain_iomin: float = Field(default=0.8, ge=0.0, le=1.0)
    ignore_zones: list[list[float]] = Field(
        default=[
            [0.0, 0.0, 0.17, 0.30],
            [0.35, 0.0, 0.65, 0.13],
            [0.82, 0.0, 1.0, 0.20],
            [0.0, 0.28, 0.12, 0.45],
            [0.0, 0.80, 0.30, 1.0],
            [0.30, 0.90, 0.70, 1.0],
            [0.55, 0.65, 1.0, 1.0],
        ],
        description="Zonas ignoradas normalizadas [x0,y0,x1,y1]",
    )
    aim_height_frac: float = Field(default=0.18, ge=0.0, le=1.0)
    counts_per_px_x: float | None = Field(default=None, ge=0.0)
    counts_per_px_y: float | None = Field(default=None, ge=0.0)
    aim_gain: float = Field(default=0.6, ge=0.0)
    aim_deadzone_px: int = Field(default=2, ge=0)
    max_step_counts: int = Field(default=400, ge=1)
    fire_tolerance_frac: float = Field(default=0.35, ge=0.0, le=2.0)
    fire_min_tolerance_px: int = Field(default=6, ge=0, description="Tolerancia mínima en píxeles para disparo, efectiva = max(frac*ancho/2, min_px)")
    shot_interval_ms: int = Field(default=140, ge=0)
    burst_max: int = Field(default=3, ge=1)
    burst_pause_ms: int = Field(default=300, ge=0)
    latency_comp_ms: int = Field(default=150, ge=0)
    acquire_timeout_s: float = Field(default=1.0, ge=0.1, le=10.0, description="Tiempo máximo en ACQUIRE sin confirmar antes de volver a PATROL")
    acquire_cooldown_s: float = Field(default=3.0, ge=0.0, le=10.0, description="Tiempo que se ignora pista no confirmada tras timeout")
    state_max_no_target_s: float = Field(default=3.0, ge=0.5, le=10.0, description="Watchdog general: máximo sin objetivo en ACQUIRE/SEARCH/REACT/RELOAD")
    reload_max_s: float = Field(default=3.0, ge=0.5, le=10.0, description="Máximo tiempo en RELOAD antes de watchdog")
    # Atascos / movimiento
    stuck_motion_thresh: float = Field(default=2.5, ge=0.0, description="Umbral de motion_score para considerar sin movimiento")
    stuck_time_s: float = Field(default=1.5, ge=0.1, le=10.0, description="Tiempo continuo bajo umbral para declarar atasco (con forward y sin giro)")
    patrol_max_straight_s: float = Field(default=8.0, ge=1.0, le=30.0, description="Máximo en PATROL forward sin giro antes de forzar giro")
    strafe_while_firing: bool = Field(default=False, description="Si false, no hace strafe cuando fire=true (parada counter-strafe para precisión)")
    # Maniobra de destrabe independiente de FPS
    stuck_retreat_s: float = Field(default=0.4, ge=0.1, le=2.0, description="Duración de retroceso en maniobra de destrabe")
    stuck_advance_s: float = Field(default=0.4, ge=0.1, le=2.0, description="Duración de avance tras giro en maniobra de destrabe")
    stuck_turn_deg_min: int = Field(default=90, ge=30, le=180, description="Ángulo mínimo de giro en maniobra de destrabe (grados)")
    stuck_turn_deg_max: int = Field(default=180, ge=30, le=360, description="Ángulo máximo de giro en maniobra de destrabe (grados)")
    stuck_maneuver_max_s: float = Field(default=2.5, ge=0.5, le=10.0, description="Timeout máximo total de maniobra de destrabe")
    stuck_turn_step_counts: int = Field(default=310, ge=10, le=500, description="Máximo counts por sub-paso en giro grande")
    stuck_turn_step_delay_ms: int = Field(default=30, ge=1, le=100, description="Delay entre sub-pasos de giro grande (ms)")
    gsi_position_enabled: bool = Field(default=False, description="Usar posición GSI si existe (opcional, desactivado por defecto)")
    stuck_min_progress_units: float = Field(default=60.0, ge=0.0, description="Progreso mínimo GSI tras destrabe")
    stuck_pos_window_s: float = Field(default=1.0, ge=0.1, le=5.0)
    stuck_pos_min_units: float = Field(default=20.0, ge=0.0)
    explore_cell_units: int = Field(default=128, ge=32, le=512)
    explore_memory_s: float = Field(default=30.0, ge=5.0, le=300.0, description="Memoria de rumbos fallidos")
    yaw_est_enabled: bool = Field(default=True, description="Usar yaw estimado por visión")
    fov_h_deg: float = Field(default=106.0, ge=60.0, le=150.0, description="FOV horizontal en grados para conversión deg->counts con px_por_grado_centro=(ancho/2)/tan(radianes(fov/2))")
    straight_max_turn_deg: float = Field(default=30.0, ge=5.0, le=90.0, description="Desplazamiento angular acumulado máximo para considerar trayecto recto en ventana patrol_max_straight_s")
    # Diagnóstico y lazo cerrado
    aim_settle_ms: int = Field(default=80, ge=0, le=500, description="Espera tras emitir movimiento de cámara antes de recalcular puntería; requiere frame capturado después de movimiento + este ms")
    stuck_window_frac: float = Field(default=0.8, ge=0.0, le=1.0, description="Fracción de frames en ventana stuck_time_s con motion bajo umbral para declarar atasco (ventana)")
    stuck_max_retries: int = Field(default=2, ge=0, le=5, description="Máx reintentos de giro si escena post-destrabe sigue igual (pared)")
    # BLOQUE 1 rendimiento
    imgsz: int = Field(default=640, ge=32, le=1280, description="Tamaño de inferencia imgsz pasado a ultralytics")
    # BLOQUE 2 combate
    lead_enabled: bool = Field(default=True, description="Predicción de movimiento con lead")
    lead_max_px: int = Field(default=80, ge=0, le=500, description="Tope de lead en píxeles")
    far_box_w_px: int = Field(default=28, ge=1, le=500, description="Ancho caja chica = lejos")
    far_tolerance_boost_px: int = Field(default=4, ge=0, le=20, description="Boost tolerancia para caja chica")
    crouch_far_enabled: bool = Field(default=False, description="Agacharse para disparar lejos")
    reload_below_frac: float = Field(default=0.25, ge=0.0, le=1.0, description="Recarga proactiva si ammo <= frac * mag_size")
    switch_target_px: int = Field(default=40, ge=0, le=500, description="Distancia al crosshair para preferir caja más grande")
    target_hold_s: float = Field(default=0.6, ge=0.0, le=5.0, description="Histéresis entre blancos")
    # BLOQUE 3 reacción
    react_enabled: bool = Field(default=True, description="REACT por daño")
    react_max_s: float = Field(default=2.0, ge=0.5, le=10.0)
    react_cooldown_s: float = Field(default=3.0, ge=0.0, le=20.0)
    search_sweep_deg: int = Field(default=60, ge=10, le=180, description="Barrido SEARCH ±60°")
    search_max_s: float = Field(default=2.5, ge=0.5, le=10.0)
    look_around_enabled: bool = Field(default=True)
    look_around_every_s: float = Field(default=6.0, ge=1.0, le=30.0)
    look_around_sweep_deg: int = Field(default=40, ge=10, le=90)
    # BLOQUE 4 diagnóstico umbrales
    diag_camera_no_response_frac: float = Field(default=0.3, ge=0.0, le=1.0)
    diag_frame_repeated_frac: float = Field(default=0.2, ge=0.0, le=1.0)
    diag_frame_age_ms: float = Field(default=250.0, ge=0.0, le=1000.0)
    diag_fps_e2e_min: float = Field(default=8.0, ge=0.0, le=100.0)
    diag_acquire_frac: float = Field(default=0.25, ge=0.0, le=1.0)
    diag_patrol_long_s: float = Field(default=10.0, ge=1.0, le=60.0)
    diag_min_turn_deg: float = Field(default=60.0, ge=0.0, le=180.0)
    # BLOQUE 6 save-raw
    save_raw_enabled: bool = Field(default=True, description="Permitir save-raw")
    save_raw_interval_s: float = Field(default=0.7, ge=0.1, le=5.0)
    save_raw_max: int = Field(default=400, ge=1, le=5000)
    expected_map: str = Field(default="de_dust2", description="Mapa esperado para preflight")
    aspect_filter_enabled: bool = Field(default=False, description="Filtrar cajas por aspecto")
    min_aspect: float = Field(default=0.5, ge=0.1, le=10.0, description="Aspecto mínimo w/h")
    max_aspect: float = Field(default=2.5, ge=0.1, le=10.0, description="Aspecto máximo w/h")
    patrol: PatrolConfig = Field(default_factory=PatrolConfig)
    # Calibración
    calibration_region: list[float] = Field(
        default=[0.25, 0.10, 0.75, 0.50],
        description="Región estable para calibración [x0,y0,x1,y1] normalizada",
    )
    calibration_exclude_zones: list[list[float]] = Field(
        default=[
            [0.0, 0.0, 0.17, 0.30],
            [0.35, 0.0, 0.65, 0.13],
            [0.82, 0.0, 1.0, 0.20],
            [0.55, 0.65, 1.0, 1.0],
        ],
        description="Zonas excluidas dentro de la región de calibración",
    )
    calibration_max_shift_px: int = Field(default=150, ge=1, description="Rango máximo de búsqueda de pico en px")
    calibration_psr_thresh: float = Field(default=8.0, ge=0.0, description="Umbral PSR para pico confiable")
    calibration_ratio_thresh: float = Field(default=1.2, ge=0.0, description="Umbral ratio pico/segundo pico")

    @field_validator("stuck_turn_deg_max", mode="after")
    @classmethod
    def _check_turn_deg(cls, v: int, info) -> int:
        # info.data contiene valores ya validados
        min_v = info.data.get("stuck_turn_deg_min") if isinstance(info.data, dict) else None
        if min_v is not None and v < min_v:
            raise ValueError("stuck_turn_deg_max debe ser >= stuck_turn_deg_min")
        return v

    @field_validator("crosshair_xy", mode="after")
    @classmethod
    def _check_crosshair(cls, v: list[int]) -> list[int]:
        if len(v) != 2:
            raise ValueError("crosshair_xy debe ser [x, y]")
        if v[0] < 0 or v[1] < 0:
            raise ValueError("crosshair_xy no puede ser negativo")
        return v

    @field_validator("ignore_zones", "calibration_exclude_zones", mode="after")
    @classmethod
    def _check_zones(cls, v: list[list[float]]) -> list[list[float]]:
        for zone in v:
            if len(zone) != 4:
                raise ValueError("Cada zona debe ser [x0,y0,x1,y1]")
            x0, y0, x1, y1 = zone
            if not (0 <= x0 <= 1 and 0 <= x1 <= 1 and 0 <= y0 <= 1 and 0 <= y1 <= 1):
                raise ValueError("Zonas deben estar normalizadas 0..1")
            if x0 >= x1 or y0 >= y1:
                raise ValueError("Zona inválida: x0<x1 y y0<y1")
        return v

    @field_validator("calibration_region", mode="after")
    @classmethod
    def _check_calib_region(cls, v: list[float]) -> list[float]:
        if len(v) != 4:
            raise ValueError("calibration_region debe ser [x0,y0,x1,y1]")
        x0, y0, x1, y1 = v
        if not (0 <= x0 <= 1 and 0 <= x1 <= 1 and 0 <= y0 <= 1 and 0 <= y1 <= 1):
            raise ValueError("Región debe estar normalizada 0..1")
        if x0 >= x1 or y0 >= y1:
            raise ValueError("Región inválida: x0<x1 y y0<y1")
        return v


class AppConfig(BaseModel):
    """Configuración completa, validada."""

    model_config = ConfigDict(frozen=True)

    game: GameConfig
    gsi: GsiConfig
    capture: CaptureConfig
    input: InputConfig
    keys: KeysConfig = Field(default_factory=KeysConfig)
    experiment: ExperimentConfig
    agent: AgentConfig = Field(default_factory=AgentConfig)
    showpos: ShowposConfig = Field(default_factory=ShowposConfig)
    getpos: GetposConfig = Field(default_factory=GetposConfig)
    nav: NavConfig = Field(default_factory=NavConfig)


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
