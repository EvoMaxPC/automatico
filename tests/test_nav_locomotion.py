# encoding: utf-8
"""Tests locomoción con controller falso y reloj inyectado, sin sleeps reales."""
import math
import pytest

from cs2bot.control.backend import FakeBackend
from cs2bot.control.controller import Controller
from cs2bot.control.emergency import EmergencyStop
from cs2bot.nav.locomotion import Locomotion
from cs2bot.nav.navmesh import make_synthetic_grid

class FakeConfig:
    class agent:
        counts_per_px_x = 4.0
        counts_per_px_y = 4.0
        fov_h_deg = 106.0
        capture_width = 1280
    class capture:
        width = 1280
        height = 720
    class nav:
        eye_height_u = 58.0
        mesh_path = ""

def _make_controller():
    backend = FakeBackend()
    emergency = EmergencyStop("f10", is_pressed=lambda: False)
    ctrl = Controller(backend, emergency, window_title=None, require_focus=False, focus_check=lambda: True)
    return ctrl, backend

def test_heading_4_cuadrantes():
    ctrl, backend = _make_controller()
    loco = Locomotion(ctrl, FakeConfig())
    # pos en 0,0 yaw 0
    cases = [
        ((100,0,0), 0.0),
        ((0,100,0), 90.0),
        ((-100,0,0), 180.0),
        ((0,-100,0), -90.0),
    ]
    for (tx,ty,_), exp_yaw in cases:
        backend.events.clear()
        loco._idx=0; loco._path=None; loco._forward_held=False; loco._pauses.clear()
        pos = (0,0,0,0)
        path = [(tx,ty,0)]
        res = loco.step(pos, path, now=0)
        # error should be exp_yaw (target - current 0)
        assert res['target_yaw'] == pytest.approx(exp_yaw, abs=0.1), f"target {tx,ty} exp {exp_yaw} got {res['target_yaw']}"
        # error también
        assert res['error'] == pytest.approx(exp_yaw, abs=0.1)

def test_normalizacion_cruzando_180():
    ctrl, backend = _make_controller()
    loco = Locomotion(ctrl, FakeConfig())
    # current yaw 170, target -170 -> error 20
    backend.events.clear()
    loco._idx=0; loco._path=None; loco._forward_held=False
    pos = (0,0,0,170)
    # target at angle -170 from origin: need point at -170 deg => dx cos(-170), dy sin(-170)
    ang = -170
    rad = math.radians(ang)
    tx = math.cos(rad)*100
    ty = math.sin(rad)*100
    path = [(tx,ty,0)]
    res = loco.step(pos, path, now=0)
    assert res['error'] == pytest.approx(20.0, abs=0.5)
    # otro cruce: current -170, target 170 -> error -20
    backend.events.clear()
    loco._idx=0; loco._path=None
    pos2 = (0,0,0,-170)
    ang2 = 170
    rad2 = math.radians(ang2)
    tx2 = math.cos(rad2)*100
    ty2 = math.sin(rad2)*100
    path2 = [(tx2,ty2,0)]
    res2 = loco.step(pos2, path2, now=0)
    assert res2['error'] == pytest.approx(-20.0, abs=0.5)

def test_error_mayor_10_no_w_menor_10_w():
    ctrl, backend = _make_controller()
    loco = Locomotion(ctrl, FakeConfig())
    # error 90 >10 -> giro, no W
    backend.events.clear()
    loco._idx=0; loco._path=None; loco._forward_held=False; loco._pauses.clear()
    pos = (0,0,0,0)
    path = [(0,100,0)]  # 90 deg
    res = loco.step(pos, path, now=0)
    assert res.get('turn') == True
    assert not any(e[0]=='key_down' and e[1]==17 for e in backend.events)  # W scancode 17
    assert any(e[0]=='mouse_move' for e in backend.events)
    # error 5 <=10 -> W, sin mouse
    backend.events.clear()
    loco._idx=0; loco._path=None; loco._forward_held=False; loco._pauses.clear()
    # target 5 deg: dx 100, dy ~8.75 (tan 5° *100)
    ang = 5
    rad = math.radians(ang)
    tx = math.cos(rad)*100
    ty = math.sin(rad)*100
    path2 = [(tx,ty,0)]
    res2 = loco.step(pos, path2, now=0)
    assert res2.get('forward') == True
    assert any(e[0]=='key_down' for e in backend.events)
    assert not any(e[0]=='mouse_move' for e in backend.events)

def test_waypoint_menos_15_avanza():
    ctrl, backend = _make_controller()
    loco = Locomotion(ctrl, FakeConfig())
    backend.events.clear()
    loco._idx=0; loco._path=None; loco._forward_held=False
    pos = (95,0,0,0)  # a 5u de (100,0)
    path = [(100,0,0),(200,0,0)]
    res = loco.step(pos, path, now=0)
    assert loco._idx == 1, f"debería avanzar a 1, got {loco._idx}"
    # también debe haber avanzado sin necesidad de giro grande
    # siguiente waypoint 200,0 error 0 -> forward
    assert res.get('forward') == True

def test_look_ahead_solo_error_menor_5():
    ctrl, backend = _make_controller()
    loco = Locomotion(ctrl, FakeConfig())
    # caso error 3 (<5) -> look-ahead
    backend.events.clear()
    loco._idx=0; loco._path=None; loco._forward_held=False; loco._pauses.clear()
    pos = (0,0,0,0)
    # path: waypoint0 al este 100,0 (yaw0 error0), waypoint1 al norte 100,100 (yaw ~45 desde pos? Actually from pos 0,0 to 100,100 yaw45)
    # Si miramos a waypoint0 error0 <5, debería hacer look-ahead a waypoint1 yaw45 error45 >10 -> girar
    # Pero nuestro test debe verificar que con error 3 sí hace look-ahead
    # Creamos waypoint0 casi alineado (2 deg error) y waypoint1 a 90 deg
    # Para eso ponemos waypoint0 a 2 deg norte del este, waypoint1 a 90 deg
    rad0 = math.radians(2)
    w0 = (math.cos(rad0)*100, math.sin(rad0)*100, 0)
    w1 = (0,100,0)
    path = [w0, w1]
    res = loco.step(pos, path, now=0)
    # con error 2 <5, debería look-ahead a w1, error ~90 -> turn
    assert res.get('look_ahead') == True
    assert res.get('turn') == True
    # caso error 10 (>=5) -> no look-ahead
    backend.events.clear()
    loco._idx=0; loco._path=None; loco._forward_held=False; loco._pauses.clear()
    # waypoint0 a 10 deg, error 10 no <5 -> no look-ahead
    rad10 = math.radians(10)
    w0b = (math.cos(rad10)*100, math.sin(rad10)*100, 0)
    w1b = (0,100,0)
    pathb = [w0b, w1b]
    resb = loco.step(pos, pathb, now=0)
    assert resb.get('look_ahead') == False

def test_nodo_3_vecinos_barrido():
    # mesh 5x5 centro tiene 4 vecinos; barrido 0,+60,-60 dividido en chunks max 200
    # cuenta: cpd ~33.7, 60°=>~2022 counts=>11 chunks, -120°=>~4044=>12 chunks (limit), 60°=>11 => total 34
    # cada |dx|≤200, suma por tramo = counts esperados ±1
    from cs2bot.nav.locomotion import _get_counts_per_deg
    mesh = make_synthetic_grid(5,5,100.0,0.0)
    ctrl, backend = _make_controller()
    loco = Locomotion(ctrl, FakeConfig(), mesh=mesh)
    pos = (200,250,0,0)  # 50u de centro 250,250 (<100) y nodo centro ≥3 vecinos
    path = [(250,250,0),(350,250,0)]
    backend.events.clear()
    loco._pauses.clear()
    loco._idx=0; loco._path=None; loco._forward_held=True
    res = loco.step(pos, path, now=0)
    assert res.get('sweep') == True
    assert res.get('intersection') == True
    assert any(e[0]=='key_up' for e in backend.events)
    moves = [e for e in backend.events if e[0]=='mouse_move']
    # cálculo esperado
    cpd = _get_counts_per_deg(FakeConfig())
    from cs2bot.nav.yaw import counts_for_yaw_delta as _c
    exp_counts_0 = _c(60, cpd)      # -60*cpd con signo real => ~-2022
    exp_counts_1 = _c(-120, cpd)    # +120*cpd => ~+4044
    exp_counts_2 = _c(60, cpd)      # ~-2022
    # chunks por tramo con tope 200 y límite 12 por ráfaga
    def chunks_for(counts):
        return min(12, (abs(counts) + 199)//200) if counts !=0 else 0
    exp_chunks_0 = chunks_for(exp_counts_0)  # 11
    exp_chunks_1 = chunks_for(exp_counts_1)  # 12 (truncado, queda resto para próximo tick)
    exp_chunks_2 = chunks_for(exp_counts_2)  # 11
    exp_total = exp_chunks_0 + exp_chunks_1 + exp_chunks_2  # 34
    # 34 movimientos: 11 para 0→+60, 12 para +60→-60 (limitado), 11 para -60→0
    assert len(moves) == exp_total, f"esperado {exp_total} moves (11+12+11), got {len(moves)} {moves}"
    for e in moves:
        # cada movimiento es ('mouse_move','dx,dy') con dx string
        dx_str = e[1].split(',')[0]
        dx = int(dx_str)
        assert abs(dx) <= 200, f"chunk |dx|{dx} >200"
    # suma por tramo = counts esperados ±1 (tolerancia redondeo)
    # moves[0:11] debe sumar exp_counts_0, [11:23] exp truncado a 12*200=2400, [23:34] exp_counts_2
    sum0 = sum(int(m[1].split(',')[0]) for m in moves[:exp_chunks_0])
    sum1 = sum(int(m[1].split(',')[0]) for m in moves[exp_chunks_0:exp_chunks_0+exp_chunks_1])
    sum2 = sum(int(m[1].split(',')[0]) for m in moves[exp_chunks_0+exp_chunks_1:])
    # primer tramo 60° => 2022 ±1
    assert abs(sum0 - exp_counts_0) <= 1, f"tramo0 sum {sum0} != {exp_counts_0}"
    # segundo tramo -120° con signo real => +4044, truncado a +2400 por límite 12*200
    exp_trunc_1 = 2400 if exp_counts_1 >0 else -2400
    assert abs(sum1 - exp_trunc_1) <= 1, f"tramo1 sum {sum1} != {exp_trunc_1} (truncado 12*200)"
    assert abs(sum2 - exp_counts_2) <= 1, f"tramo2 sum {sum2} != {exp_counts_2}"
    assert len(loco._pauses) >= 4
    assert loco._pauses[0] == pytest.approx(0.2, abs=0.01)
    assert loco._pauses[1] == pytest.approx(0.3, abs=0.01)
    assert loco._forward_held == False

def test_sin_path_recovery():
    ctrl, backend = _make_controller()
    loco = Locomotion(ctrl, FakeConfig())
    backend.events.clear()
    loco._pauses.clear()
    pos = (0,0,0,0)
    res = loco.step(pos, None, now=0)
    assert res.get('recovery') == True
    assert res.get('replan') == True
    # debe haber giro 90° (mouse) y W 500ms
    moves = [e for e in backend.events if e[0]=='mouse_move']
    assert len(moves) >= 1
    downs = [e for e in backend.events if e[0]=='key_down']
    ups = [e for e in backend.events if e[0]=='key_up']
    assert len(downs) >= 1 and len(ups) >= 1
    assert any(p == pytest.approx(0.5, abs=0.01) for p in loco._pauses)

def test_pos_formatos():
    ctrl, backend = _make_controller()
    loco = Locomotion(ctrl, FakeConfig())
    path = [(100,0,0)]
    # tuple
    res1 = loco.step((0,0,0,0), path, now=0)
    assert 'error' in res1
    loco._idx=0; loco._path=None
    # dict
    res2 = loco.step({'x':0,'y':0,'z':0,'yaw':0}, path, now=0)
    assert 'error' in res2
    loco._idx=0; loco._path=None
    # object
    class Obj:
        x=0; y=0; z=0; yaw=0
    res3 = loco.step(Obj(), path, now=0)
    assert 'error' in res3

def test_no_sleep_reales():
    # verifica que con FakeBackend no se hace sleep real (pausas registradas pero no bloquean)
    import time
    ctrl, backend = _make_controller()
    loco = Locomotion(ctrl, FakeConfig())
    start = time.monotonic()
    pos=(0,0,0,0)
    path=[(0,100,0)]  # 90 deg turn
    loco.step(pos, path, now=0)
    elapsed = time.monotonic() - start
    assert elapsed < 0.1, "no debe haber sleeps reales con FakeBackend"
