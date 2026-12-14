"""Conversión yaw <-> mouse counts con convención real del juego.

Evidencia medida en log real runs/agent/20261213_225318 HEAD 3dac27d (no discutible):
(a) Entre t=33.4 y 47.0s ciclo límite: yaw 118.0 err +173 dx +5822 -> yaw 52.0 (baja 66°),
    yaw 52.0 err -121 dx -4076 -> yaw 118.0 (sube 66°), se repite ~50 veces con goal fijo yaw -69 (=291).
    Cada ráfaga 12*200=2400 counts -> 66.0° => 36.4 counts/deg reales.
    El estimador nominal 33.7 está cerca pero el real es 36.4.
(b) dx POSITIVO hace BAJAR yaw; dx NEGATIVO hace SUBIR yaw (pendiente -0.021 a -0.024).
(c) El código mandaba dx con MISMO signo que err (+173 -> +5822) => realimentación positiva,
    cada ráfaga se alejaba 66° del objetivo. Bug de signo, no de magnitud.

Convención real:
    Para SUBIR yaw en X grados (aumentar), mandar dx = -X * cpd.
    Para BAJAR yaw en X grados (disminuir), mandar dx = +X * cpd.
    Equivalente: counts_for_yaw_delta(delta) = -delta * cpd
    donde delta = target_yaw - current_yaw (error normalizado).
    CPD real medido = 36.4 counts/deg; nominal estimado = ~33.7.

Esta es la ÚNICA función permitida para convertir delta yaw -> counts en navegación.
Prohibido duplicar la fórmula en otros sitios.
"""

from __future__ import annotations

# Constante documentada con evidencia (a)-(c)
CPD_REAL_MEASURED: float = 36.4  # counts por grado, medido 2400/66.0, no 33.7 nominal
CPD_NOMINAL: float = 33.7  # fallback si no hay config

def counts_for_yaw_delta(deg_delta: float, cpd: float | None = None) -> int:
    """Convierte delta de yaw (grados) a counts de mouse con signo real.

    Args:
        deg_delta: cuanto debe CAMBIAR el yaw (target - current, en grados, normalizado [-180,180]).
                   Positivo = subir yaw (ej +10°), negativo = bajar yaw.
        cpd: counts por grado. Si None usa CPD_REAL_MEASURED (36.4).

    Returns:
        dx a mandar a controller.mouse_move(dx, 0). Con la convención real:
        - Para subir yaw (+10°) => dx = -10*cpd (negativo)
        - Para bajar yaw (-10°) => dx = +10*cpd (positivo)
        Es decir dx = -deg_delta * cpd.

    Evidencia: err +173° (subir) con bug mandaba +5822 (positivo) y el yaw BAJÓ 66° a 52°,
    en vez de subir a 291°. Con fix debe mandar -6297 (= -173*36.4) y subiría.
    """
    if cpd is None:
        cpd = CPD_REAL_MEASURED
    # Signo invertido respecto al bug original (era +deg*cpd, ahora -deg*cpd)
    return int(round(-deg_delta * float(cpd)))

def deg_for_counts(counts: int, cpd: float | None = None) -> float:
    """Inversa: que delta yaw produce dx counts. dx>0 => yaw baja (negativo)."""
    if cpd is None:
        cpd = CPD_REAL_MEASURED
    if cpd == 0:
        return 0.0
    return -float(counts) / float(cpd)
