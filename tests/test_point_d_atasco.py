"""Punto D: atasco sin posición, yaw_est, exploración."""
import random
from cs2bot.config import load_config
from cs2bot.agent.policy import Policy
from cs2bot.agent.state import AgentState

def _alive():
    return AgentState(alive=True, health=100, ammo_clip=30, ammo_reserve=90, weapon_name="w", round_phase="live", is_stale=False, has_gsi=True, received_at=0)

def test_d_atasco_sin_posicion_motion_time(tmp_path):
    cfg=load_config()
    # motion bajo + W activo => motion
    t=[0.0]
    def clock(): return t[0]
    pol=Policy(cfg.agent, cfg.keys, rng=random.Random(0), clock=clock, capture_width=1280)
    alive=_alive()
    found=False
    for i in range(50):
        act=pol.update(alive, [], [], None, frame_t=t[0], motion_score=1.0)
        if act.state=="STUCK_MANEUVER":
            assert act.stuck_reason in ("motion","time")
            found=True
            break
        t[0]+=0.1
    assert found, "debe atascarse con motion bajo"
    # criterio por tiempo: motion alto pero tiempo recto
    t=[0.0]
    cfg2=cfg.agent.model_copy(update={"patrol_max_straight_s":1.0, "stuck_time_s":10})
    pol2=Policy(cfg2, cfg.keys, rng=random.Random(0), clock=lambda: t[0], capture_width=1280)
    pol2.last_turn_t=t[0]  # reset
    found2=False
    for i in range(30):
        act=pol2.update(alive, [], [], None, frame_t=t[0], motion_score=10.0)
        if act.state=="STUCK_MANEUVER":
            assert act.stuck_reason=="time"
            found2=True
            break
        t[0]+=0.1
    assert found2, "debe atascarse por tiempo recto"

def test_d_yaw_est_y_memoria():
    cfg=load_config()
    pol=Policy(cfg.agent, cfg.keys, rng=random.Random(0), clock=lambda:0, capture_width=1280)
    # simular giros medidos
    pol.update(_alive(), [], [], None, frame_t=0, vision_yaw_deg=30, vision_confidence=0.8)
    assert abs(pol.yaw_est -30) <0.1
    pol.update(_alive(), [], [], None, frame_t=0.1, vision_yaw_deg=40, vision_confidence=0.9)
    assert abs(pol.yaw_est -70) <0.1
    # recordar fallo y no elegir rumbo a <45°
    t=0.0
    pol._remember_failed_heading(0.0, t)
    assert pol._is_heading_blocked(20, t+5) is True
    assert pol._is_heading_blocked(50, t+5) is False
    # después de 31s expira
    assert pol._is_heading_blocked(20, t+31) is False

def test_d_exploracion_no_interfiere_estados(tmp_path):
    cfg=load_config()
    pol=Policy(cfg.agent, cfg.keys, rng=random.Random(1), clock=lambda:0, capture_width=1280)
    # ENGAGE no debe ser interrumpido por exploración
    from cs2bot.vision.detector import Detection
    from cs2bot.agent.tracker import Track
    det=Detection(cls=0, name="ct", conf=0.9, x1=620,y1=350,x2=660,y2=390)
    tr=Track(id=1, det=det, hits=2, confirmed=True)
    act=pol.update(_alive(), [tr], [], tr, frame_t=0)
    assert act.state=="ENGAGE"
    # ACQUIRE tampoco
    pol2=Policy(cfg.agent, cfg.keys, rng=random.Random(1), clock=lambda:0, capture_width=1280)
    det2=Detection(cls=0, name="ct", conf=0.4, x1=100,y1=100,x2=200,y2=200)
    tr2=Track(id=2, det=det2, hits=0, confirmed=False)
    act2=pol2.update(_alive(), [], [tr2], None, frame_t=0)
    assert act2.state=="ACQUIRE"

def test_d_destrabe_alterna_lado():
    cfg=load_config()
    pol=Policy(cfg.agent, cfg.keys, rng=random.Random(0), clock=lambda:0, capture_width=1280)
    # forzar destrabes rápidos y verificar alternancia
    pol._start_stuck_maneuver("motion")
    first_side = 1 if pol._stuck_turn_deg>0 else -1
    # simular 1s después, debe alternar
    pol.clock=lambda:1.0
    pol._start_stuck_maneuver("motion")
    second_side = 1 if pol._stuck_turn_deg>0 else -1
    assert first_side != second_side, "debe alternar lado si <10s"
