"""Punto C: giro medido por imagen 160x90 phaseCorrelate, lazo cerrado ±15° 20 pasos."""
import numpy as np
import cv2
import math
from cs2bot.agent.vision_yaw import estimate_yaw_deg
from cs2bot.config import load_config

def _make_frame(w=1280,h=720, seed=0):
    rng=np.random.RandomState(seed)
    img=rng.randint(0,255,(h,w,3),dtype=np.uint8)
    return img

def test_c_estimate_yaw_simple():
    cfg=load_config()
    frame0=_make_frame(seed=0)
    # desplazar derecha 40 px con roll (simula rotación cámara sin borde negro)
    frame1=np.roll(frame0, shift=40, axis=1)
    cpx=4.0; fov=106; w=1280
    yaw,resp=estimate_yaw_deg(frame0, frame1, cpx, fov, w, ignore_zones=cfg.agent.ignore_zones)
    assert yaw is not None, "debe medir desplazamiento"
    f_px=(w/2)/math.tan(math.radians(fov/2))
    px_per_deg=f_px*math.pi/180
    expected=40/px_per_deg
    assert abs(yaw - expected) < 1.5, f"yaw {yaw} expected {expected} resp {resp}"
    assert resp >0.3

def test_c_baja_conf_invalida():
    cfg=load_config()
    # imagen sin textura -> baja response
    frame0=np.zeros((720,1280,3),dtype=np.uint8)
    frame1=np.zeros((720,1280,3),dtype=np.uint8)
    yaw,resp=estimate_yaw_deg(frame0, frame1, 4.0, 106, 1280, ignore_zones=cfg.agent.ignore_zones)
    # puede ser None o resp baja
    if yaw is not None:
        assert resp <0.3 or yaw==0
    else:
        assert resp <0.5

def test_c_lazo_cerrado_sim():
    from cs2bot.sim.patrol_sim import run_simulation
    # run sim and check turn_measured within ±15° of commanded or invalid handled
    r=run_simulation(seed=0, seconds=20)
    for cmd,meas in zip(r['turn_commanded'], r['turn_measured']):
        if meas is not None and cmd is not None:
            # if medición válida, debe estar dentro de ±15° or ruido ±10% +15° allowed
            # Para sim sintético, meas = cmd *0.9-1.1 => diferencia <10%+15
            diff=abs(cmd-meas)
            assert diff <= max(15, abs(cmd)*0.15), f"cmd {cmd} meas {meas} diff {diff}"

def test_c_log_fields(tmp_path):
    from cs2bot.sim.patrol_sim import run_simulation
    out=tmp_path/"c_log"
    r=run_simulation(seed=1, seconds=10, output_dir=out)
    lp=out/"log.jsonl"
    assert lp.exists()
    txt=lp.read_text(encoding="utf-8")
    assert "turn_deg_commanded" in txt
    assert "turn_deg_measured" in txt
    assert "yaw_est" in txt
