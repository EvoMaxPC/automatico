"""Cálculo de mira y ráfagas (Bloque A)."""

from __future__ import annotations

import time
from dataclasses import dataclass

from cs2bot.config import AgentConfig
from cs2bot.vision.detector import Detection


def aim_point(det: Detection, aim_height_frac: float) -> tuple[float, float]:
    """Punto de apuntado: x centro, y = y1 + frac * alto."""
    cx = (det.x1 + det.x2) / 2.0
    y = det.y1 + aim_height_frac * (det.y2 - det.y1)
    return (cx, y)


def error_to_counts(
    err_px: float,
    counts_per_px: float | None,
    gain: float,
    deadzone_px: float,
    max_step: int,
) -> int:
    """Convierte error en píxeles a counts de mouse.

    - Si counts_per_px es None (sin calibración) retorna 0.
    - Aplica deadzone: si |err| < deadzone => 0.
    - Luego: counts = err * counts_per_px * gain, clamp a ±max_step y redondeo.
    """
    if counts_per_px is None:
        return 0
    if abs(err_px) < deadzone_px:
        return 0
    counts = err_px * counts_per_px * gain
    # clamp
    if counts > max_step:
        counts = max_step
    elif counts < -max_step:
        counts = -max_step
    return int(round(counts))


def to_counts(
    err_x: float,
    err_y: float,
    cfg: AgentConfig,
) -> tuple[int, int]:
    """Wrapper que usa cfg para ambos ejes."""
    dx = error_to_counts(err_x, cfg.counts_per_px_x, cfg.aim_gain, cfg.aim_deadzone_px, cfg.max_step_counts)
    dy = error_to_counts(err_y, cfg.counts_per_px_y, cfg.aim_gain, cfg.aim_deadzone_px, cfg.max_step_counts)
    return dx, dy


def deg_to_counts(deg: float, fov_h_deg: float, capture_width: int, counts_per_px: float | None) -> int:
    """Convierte grados horizontales a counts de mouse (proyección perspectiva centro).

    Fórmula (documentada en config.yaml field fov_h_deg):
        f_px = (ancho/2) / tan(radianes(fov_h_deg/2))   # distancia focal en px
        px_por_grado_centro = f_px * π/180               # ≈8.4 px/° para 1280x720 fov 106°
        counts_por_grado = counts_per_px * px_por_grado_centro
        counts = grados * counts_por_grado

    Ej: width 1280, fov 106° => f≈482 px, px/deg≈8.42, con counts_per_px 4.0 => ~33.7 counts/deg,
    135° => ~4535 counts. Si counts_per_px es None, retorna 0.
    """
    if counts_per_px is None:
        raise ValueError("counts_per_px es None: falta calibración; config.yaml debe tener counts_per_px_x/y = 4.0")
    if fov_h_deg <= 0 or capture_width <= 0:
        return 0
    import math
    f_px = (capture_width / 2.0) / math.tan(math.radians(fov_h_deg / 2.0))
    px_per_deg = f_px * math.pi / 180.0
    counts_per_deg = counts_per_px * px_per_deg
    return int(round(deg * counts_per_deg))


def counts_to_deg(counts: int, fov_h_deg: float, capture_width: int, counts_per_px: float | None) -> float:
    """Inversa de deg_to_counts: convierte counts a grados (centro)."""
    if counts_per_px is None or counts_per_px == 0 or fov_h_deg <= 0 or capture_width <= 0:
        return 0.0
    import math
    f_px = (capture_width / 2.0) / math.tan(math.radians(fov_h_deg / 2.0))
    px_per_deg = f_px * math.pi / 180.0
    counts_per_deg = counts_per_px * px_per_deg
    return float(counts) / counts_per_deg


def should_fire(
    det: Detection,
    crosshair_xy: list[int],
    aim_height_frac: float,
    fire_tolerance_frac: float,
    fire_min_tolerance_px: int = 6,
) -> bool:
    """¿Debería disparar?

    Fórmula documentada:
        error_x = aim_x - crosshair_x
        error_y = aim_y - crosshair_y
        tol_x = max(fire_tolerance_frac * (ancho_caja/2), fire_min_tolerance_px)
        tol_y = max(fire_tolerance_frac * (alto_caja/2), fire_min_tolerance_px)
        fire si |error_x| < tol_x y |error_y| < tol_y

    Es decir, la mira debe estar dentro de un rectángulo centrado en la caja
    cuyo tamaño es fire_tolerance_frac del tamaño de la caja, pero nunca
    menor que fire_min_tolerance_px (default 6) para no ser demasiado estricto
    en cajas lejanas pequeñas. Con frac=0.35, se exige estar dentro del 35%
    central de la caja o al menos 6 px.
    """
    if det.width <= 0 or det.height <= 0:
        return False
    aim_x, aim_y = aim_point(det, aim_height_frac)
    err_x = aim_x - crosshair_xy[0]
    err_y = aim_y - crosshair_xy[1]
    tol_x = max(fire_tolerance_frac * (det.width / 2.0), float(fire_min_tolerance_px))
    tol_y = max(fire_tolerance_frac * (det.height / 2.0), float(fire_min_tolerance_px))
    return abs(err_x) < tol_x and abs(err_y) < tol_y


@dataclass
class BurstController:
    """Control de ráfagas con reloj inyectable."""

    burst_max: int = 3
    shot_interval_ms: int = 140
    burst_pause_ms: int = 300
    clock: callable = time.monotonic  # type: ignore

    def __post_init__(self):
        self.shots_in_burst: int = 0
        self.last_shot_t: float | None = None
        self.burst_pause_until: float | None = None

    def can_fire(self, now: float | None = None) -> bool:
        """¿Puede disparar ahora? Respeta intervalo y pausa de ráfaga."""
        if now is None:
            now = self.clock()
        if self.burst_pause_until is not None:
            if now < self.burst_pause_until:
                return False
            else:
                self.burst_pause_until = None
                self.shots_in_burst = 0
        if self.last_shot_t is None:
            return True
        elapsed_ms = (now - self.last_shot_t) * 1000.0
        if elapsed_ms < self.shot_interval_ms:
            return False
        return True

    def block_reason(self, now: float | None = None) -> str | None:
        """Retorna motivo por el que no puede disparar, o None si puede."""
        if now is None:
            now = self.clock()
        if self.burst_pause_until is not None and now < self.burst_pause_until:
            return "burst_pause"
        if self.last_shot_t is not None:
            elapsed_ms = (now - self.last_shot_t) * 1000.0
            if elapsed_ms < self.shot_interval_ms:
                return "shot_interval"
        return None

    def notify_shot(self, now: float | None = None) -> None:
        """Registrar que se disparó."""
        if now is None:
            now = self.clock()
        self.last_shot_t = now
        self.shots_in_burst += 1
        if self.shots_in_burst >= self.burst_max:
            # iniciar pausa
            self.burst_pause_until = now + (self.burst_pause_ms / 1000.0)
            self.shots_in_burst = 0

    def reset(self):
        self.shots_in_burst = 0
        self.last_shot_t = None
        self.burst_pause_until = None
