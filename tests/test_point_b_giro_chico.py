"""Punto B: causa raíz giro chico, siempre usa config, sin fallback, tabla MAX."""
import math
from pathlib import Path
from cs2bot.config import load_config
from cs2bot.agent.aim import deg_to_counts
from cs2bot.control.controller import MAX_MOUSE_STEP, MAX_MOUSE_STEP_STUCK
import pytest

def test_b_usa_config_sin_fallback():
    cfg = load_config()
    assert cfg.agent.counts_per_px_x == 4.0, "config.yaml debe tener 4.0"
    assert cfg.agent.counts_per_px_y == 4.0
    # deg_to_counts con None debe dar error claro, no 0 silencioso
    with pytest.raises((ValueError, RuntimeError)):
        deg_to_counts(90, 106, 1280, None)
    # con config real: 90° y 180° ≈ grados*counts_per_deg ±5%
    f_px = (1280/2)/math.tan(math.radians(106/2))
    px_per_deg = f_px*math.pi/180
    cpd = 4.0*px_per_deg
    for deg in [90,180]:
        counts = deg_to_counts(deg, 106, 1280, 4.0)
        expected = deg * cpd
        # ±5%
        assert abs(counts - expected) / expected < 0.05, f"{deg}° counts {counts} expected {expected}"
        # ejecutados completos en pasos ≤310
        step_max = cfg.agent.stuck_turn_step_counts
        assert step_max == 310
        steps = math.ceil(abs(counts)/step_max)
        assert steps <= 20, f"{deg}° necesita {steps} pasos >20"
        # verificar que MAX permite chunk sin recorte
        assert MAX_MOUSE_STEP_STUCK == 310, "MAX_MOUSE_STEP_STUCK debe ser 310 = step_counts"
        assert MAX_MOUSE_STEP == 200, "MAX normal 200"

def test_b_tabla_max():
    # tabla única: verificar valores y justificar (doc ya contiene)
    assert MAX_MOUSE_STEP == 200  # seguridad aim normal
    assert MAX_MOUSE_STEP_STUCK == 310  # = stuck_turn_step_counts para destrabe sin fragmentar
    cfg = load_config()
    assert cfg.agent.stuck_turn_step_counts == 310
    assert cfg.agent.stuck_turn_step_delay_ms == 30
    # doc existe
    p = Path("docs/STUCK_INVESTIGACION.md")
    assert p.exists()
    txt = p.read_text(encoding="utf-8")
    assert "MAX_MOUSE_STEP" in txt
    assert "stuck_turn_step_counts" in txt
    assert "counts_per_px" in txt

def test_b_policy_usa_config_no_fallback():
    from cs2bot.agent.policy import Policy
    import random
    cfg = load_config()
    # Policy con AgentConfig() default (None) debe resolver via load_config, no fallback 400
    from cs2bot.config import AgentConfig
    empty = AgentConfig()  # counts None
    assert empty.counts_per_px_x is None
    pol = Policy(empty, cfg.keys, rng=random.Random(0), clock=lambda:0, capture_width=1280)
    # debe poder convertir 90° usando config.yaml 4.0 sin error — signo real dx = -deg*cpd
    cnt = pol._deg_to_counts(90)
    f_px = (1280/2)/math.tan(math.radians(106/2))
    cpd = 4.0* f_px*math.pi/180
    assert abs(abs(cnt) - 90*cpd) / (90*cpd) < 0.05
    assert cnt < 0, "dx para +90° debe ser negativo (subir yaw: dx=-deg*cpd)"
