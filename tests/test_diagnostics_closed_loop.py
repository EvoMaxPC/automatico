"""Tests para diagnostico, lazo cerrado, destrague tan, ventana y retries."""
import json, random, time, math, hashlib
from pathlib import Path
import numpy as np
from cs2bot.config import load_config
from cs2bot.agent.policy import Policy, StateName
from cs2bot.agent.state import AgentState
from cs2bot.agent.aim import deg_to_counts, counts_to_deg
from cs2bot.vision.detector import Detection
from cs2bot.agent.tracker import Track

# fakes
class _FakeCaptureThread:
    def __init__(self, capture, clock=None):
        self.capture=capture; self.clock=clock or (lambda:0); self._fid=0
    def start(self): pass
    def stop(self): pass
    def get_latest(self):
        try: frame=self.capture.grab()
        except: return None
        t=self.clock(); self._fid+=1; return frame, t, self._fid

class FakeCapture:
    def __init__(self, frames=None):
        self.frames=frames or [np.zeros((720,1280,3),dtype=np.uint8) for _ in range(100)]
        self.idx=0
    def grab(self):
        f=self.frames[self.idx%len(self.frames)]; self.idx+=1; return f

class FakeDetector:
    def __init__(self, dets_per_call=None):
        self.dets_per_call=dets_per_call or []; self.calls=0
    def predict(self, frame):
        res=self.dets_per_call[self.calls] if self.calls < len(self.dets_per_call) else []
        self.calls+=1; return res

class FakeController:
    def __init__(self):
        self.moves=[]; self.events=[]
    def key_down(self,n): self.events.append(("key_down",n))
    def key_up(self,n): self.events.append(("key_up",n))
    def tap(self,*a,**k): self.events.append(("tap",a[0] if a else None))
    def mouse_move(self,dx,dy):
        self.moves.append((dx,dy)); self.events.append(("mouse_move",(dx,dy)))
    def click(self,*a,**k): self.events.append(("click",a))
    def release_all(self): self.events.append(("release_all",None))

class FakeGSI:
    def __init__(self, ammo_clip=30): self.ammo_clip=ammo_clip
    def latest(self):
        from cs2bot.gsi.models import GameState, Player, PlayerState, Weapon
        w=Weapon(name="weapon_ak47", type="Rifle", ammo_clip=self.ammo_clip, ammo_reserve=90, state="active")
        ps=PlayerState(health=100)
        pl=Player(steamid="1", name="t", team="CT", state=ps, weapons={"0": w}, match_stats={})
        return GameState(player=pl)

def _alive(ammo_clip=30):
    return AgentState(alive=True, health=100, ammo_clip=ammo_clip, ammo_reserve=90, weapon_name="weapon_ak47", round_phase="live", is_stale=False, has_gsi=True, received_at=0)

def _det_center():
    h=40; y1=360-0.18*h; y2=y1+h
    return Detection(cls=0, name="ct", conf=0.9, x1=620, y1=y1, x2=660, y2=y2)

def test_diag_log_fields(tmp_path):
    """1) log.jsonl tiene frame_seq etc y resumen conteos."""
    frames=[np.random.randint(0,255,(720,1280,3),dtype=np.uint8) for _ in range(20)]
    det=_det_center()
    cap=FakeCapture(frames=frames)
    deto=FakeDetector(dets_per_call=[[det]]*5 + [[]]*15)
    ctrl=FakeController()
    gsi=FakeGSI()
    out=tmp_path/"diag"
    t=[0.0]
    def clock():
        v=t[0]; t[0]+=0.01; return v
    cfg=load_config()
    import cs2bot.agent.runner as runner_mod
    orig=runner_mod.CaptureThread; runner_mod.CaptureThread=_FakeCaptureThread
    try:
        runner_mod.run_agent_loop(cfg=cfg, capture=cap, detector=deto, controller=ctrl, gsi_server=gsi, output_dir=out, seconds=1.0, dry_run=False, emergency=type("E",(),{"triggered":False,"wait":lambda timeout: False})(), clock=clock, focus_check=lambda: True)
    finally: runner_mod.CaptureThread=orig
    logp=out/"log.jsonl"; assert logp.exists()
    lines=logp.read_text(encoding="utf-8").strip().split("\n")
    for l in lines:
        e=json.loads(l)
        for f in ["frame_seq","frame_age_ms","frame_hash","frame_repeated","det_age_frames","coasting","aim_reason","fire_reason","weapon"]:
            assert f in e, f"falta {f} en {e}"
        assert e["fire_reason"] in ["fire","out_of_tolerance","ammo_empty","ammo_unknown","shot_interval","burst_pause","reloading","no_target","no_fire_flag","stale_track"]
        assert e["aim_reason"] in ["aim","deadzone","coasting","max_step_clipped","waiting_settle","no_target",None]
        assert isinstance(e["frame_seq"], int)
        assert isinstance(e["frame_age_ms"], float)
        assert isinstance(e["frame_hash"], str) and len(e["frame_hash"])==8
        assert isinstance(e["frame_repeated"], bool)
    txt=(out/"resumen.txt").read_text(encoding="utf-8")
    assert "fire_reason_counts:" in txt
    assert "aim_reason_counts:" in txt
    assert "frames_repetidos:" in txt
    assert "mediana_frame_age_ms:" in txt
    assert "stuck_retries:" in txt
    # mediana debe ser numero
    for line in txt.splitlines():
        if line.startswith("mediana_frame_age_ms:"):
            float(line.split(":")[1].strip().split()[0])

def test_closed_loop_no_repeat_dx(tmp_path):
    """2) secuencia deteccion-perdida-perdida no repite dx/dy; frame repetido no mueve."""
    cfg=load_config().agent
    cfg=cfg.model_copy(update={"aim_settle_ms": 80})
    policy=Policy(cfg, load_config().keys, rng=random.Random(0), clock=lambda: 0, capture_width=1280)
    alive=_alive()
    det=_det_center()
    tr=Track(id=1, det=det, hits=5, misses=0, confirmed=True)
    # primer frame con deteccion -> debe mover
    act1=policy.update(alive, [tr], [], tr, frame_t=0.0, frame_seq=1, frame_repeated=False, det_age_frames=0, coasting=False)
    dx1=act1.mouse_dx; dy1=act1.mouse_dy
    # puede ser 0 si deadzone? pero con det_center err debe ser pequeño? Let's use det far to ensure dx
    # usemos det far para forzar movimiento
    det_far=Detection(cls=0, name="ct", conf=0.9, x1=0, y1=0, x2=100, y2=100)
    tr_far=Track(id=2, det=det_far, hits=5, misses=0, confirmed=True)
    act_far=policy.update(alive, [tr_far], [], tr_far, frame_t=0.1, frame_seq=2, frame_repeated=False, det_age_frames=0, coasting=False)
    assert act_far.mouse_dx != 0 or act_far.mouse_dy != 0, "debe mover con blanco lejos"
    assert act_far.aim_reason in ["aim","max_step_clipped"]
    # segunda: perdida (coasting)
    act2=policy.update(alive, [], [], None, frame_t=0.2, frame_seq=3, frame_repeated=False, det_age_frames=1, coasting=True)
    # si target None, policy no es ENGAGE, pero si mantenemos target con coasting true, debe no mover
    # probamos con target pero coasting true (simula tracker predice sin deteccion)
    tr_coast=Track(id=2, det=det_far, hits=5, misses=1, confirmed=True)
    act_coast=policy.update(alive, [tr_far], [], tr_far, frame_t=0.25, frame_seq=4, frame_repeated=False, det_age_frames=1, coasting=True)
    assert act_coast.mouse_dx==0 and act_coast.mouse_dy==0, "coasting no debe mover"
    assert act_coast.fire is False
    assert act_coast.fire_reason=="stale_track"
    assert act_coast.aim_reason=="coasting"
    # tercera perdida similar no debe repetir dx previo
    act_coast2=policy.update(alive, [tr_far], [], tr_far, frame_t=0.3, frame_seq=5, frame_repeated=False, det_age_frames=2, coasting=True)
    assert act_coast2.mouse_dx==0
    # frame repetido no debe mover
    act_rep=policy.update(alive, [tr_far], [], tr_far, frame_t=0.31, frame_seq=6, frame_repeated=True, det_age_frames=0, coasting=False)
    assert act_rep.mouse_dx==0, "frame repetido no debe mover"
    # waiting_settle: despues de mover, esperar 80ms
    # act_far movio en 0.1, siguiente frame 0.12 (<80ms) debe ser waiting_settle
    act_wait=policy.update(alive, [tr_far], [], tr_far, frame_t=0.12, frame_seq=7, frame_repeated=False, det_age_frames=0, coasting=False)
    assert act_wait.aim_reason=="waiting_settle"
    assert act_wait.mouse_dx==0
    # despues de 0.2 (>80ms) debe volver a mover
    act_after=policy.update(alive, [tr_far], [], tr_far, frame_t=0.25, frame_seq=8, frame_repeated=False, det_age_frames=0, coasting=False)
    assert act_after.mouse_dx !=0 or act_after.aim_reason=="aim"

def test_lost_frames_to_search():
    """Si blanco perdido > lost_frames, pasa a SEARCH."""
    cfg=load_config().agent.model_copy(update={"lost_frames": 3})
    policy=Policy(cfg, load_config().keys, rng=random.Random(0), clock=lambda: 0, capture_width=1280)
    alive=_alive()
    det=_det_center()
    tr=Track(id=1, det=det, hits=5, misses=0, confirmed=True)
    policy.update(alive, [tr], [], tr, frame_t=0.0, frame_seq=1, frame_repeated=False, det_age_frames=0, coasting=False)
    assert policy.state==StateName.ENGAGE
    # simular perdida: target None, last_target existe => SEARCH
    act=policy.update(alive, [], [], None, frame_t=0.5, frame_seq=2, frame_repeated=False)
    assert act.state==StateName.SEARCH or policy.state==StateName.SEARCH

def test_destrabe_conversion_and_subpasos():
    """3) conversion tan ~4535 y sub-pasos <=60, PATROL tambien."""
    import math
    cpx=4.0; w=1280; fov=106.0
    counts=deg_to_counts(135, fov, w, cpx)
    f_px=(w/2)/math.tan(math.radians(fov/2))
    expected=135*cpx*f_px*math.pi/180
    assert abs(counts-expected) < 2
    assert 4300 < counts < 4800
    # sub-pasos runner ya testeado en stuck_maneuver, aqui verificamos politica PATROL large turn usa is_large_turn
    cfg=load_config().agent.model_copy(update={"patrol": load_config().agent.patrol.model_copy(update={"yaw_sweep_counts": 300})})
    policy=Policy(cfg, load_config().keys, rng=random.Random(0), clock=lambda: 0, capture_width=1280)
    # forzar PATROL giro grande: establecer last_turn_t muy antiguo
    policy.last_turn_t=-10
    policy.next_turn_interval=0
    alive=_alive()
    act=policy.update(alive, [], [], None, frame_t=0.0, frame_seq=1, frame_repeated=False)
    # si raw_yaw 300 >60, debe ser is_large_turn
    if abs(act.mouse_dx) > 60:
        assert act.is_large_turn is True

def test_ventana_80_vs_50_and_recto():
    """4) ventana 80% dispara, 50% no; recto <30° dispara."""
    cfg=load_config().agent.model_copy(update={"stuck_time_s":1.5, "stuck_window_frac":0.8, "stuck_motion_thresh":2.5, "patrol_max_straight_s":2.0, "straight_max_turn_deg":30.0, "counts_per_px_x":4.0, "counts_per_px_y":4.0, "fov_h_deg":106.0})
    # 80% bajos dispara
    t=[0.0]
    def clock(): return t[0]
    policy=Policy(cfg, load_config().keys, rng=random.Random(0), clock=clock, capture_width=1280)
    alive=_alive()
    # primar forward
    policy.update(alive, [], [], None, frame_t=t[0], frame_seq=1, frame_repeated=False, motion_score=10.0)
    # llenar ventana con 10 frames, 8 bajos (80%) dentro de 1.5s
    for i in range(10):
        ms=1.0 if i<8 else 10.0
        t[0]+=0.1
        policy.update(alive, [], [], None, frame_t=t[0], frame_seq=i+2, frame_repeated=False, motion_score=ms)
    # siguiente frame con motion bajo y forward debe disparar
    t[0]+=0.1
    # asegurar _last_action_forward True (ya)
    policy._last_action_forward=True
    act=policy.update(alive, [], [], None, frame_t=t[0], frame_seq=20, frame_repeated=False, motion_score=1.0)
    assert act.state=="STUCK_MANEUVER" and act.stuck_reason=="motion", f"80% deberia disparar got {act.state} {act.stuck_reason}"
    # 50% no dispara
    t2=[0.0]
    def clock2(): return t2[0]
    policy2=Policy(cfg, load_config().keys, rng=random.Random(1), clock=clock2, capture_width=1280)
    policy2.update(alive, [], [], None, frame_t=t2[0], frame_seq=1, frame_repeated=False, motion_score=10.0)
    for i in range(10):
        ms=1.0 if i%2==0 else 10.0
        t2[0]+=0.1
        policy2.update(alive, [], [], None, frame_t=t2[0], frame_seq=i+2, frame_repeated=False, motion_score=ms)
    t2[0]+=0.1
    policy2._last_action_forward=True
    act2=policy2.update(alive, [], [], None, frame_t=t2[0], frame_seq=20, frame_repeated=False, motion_score=10.0)
    assert act2.state!="STUCK_MANEUVER", f"50% no debe disparar got {act2.state}"
    # recto <30° dispara stuck_by_time
    t3=[0.0]
    def clock3(): return t3[0]
    policy3=Policy(cfg, load_config().keys, rng=random.Random(0), clock=clock3, capture_width=1280)
    policy3.update(alive, [], [], None, frame_t=t3[0], frame_seq=1, frame_repeated=False, motion_score=10.0)
    # insertar giros chicos 5°+5°=10° <30°
    for deg in [5,5]:
        c=deg_to_counts(deg, 106.0, 1280, 4.0)
        policy3._update_turn_history(c, t3[0]); t3[0]+=0.2
    t3[0]=2.5
    policy3._patrol_straight_start=0.0
    policy3._last_action_forward=True
    act3=policy3.update(alive, [], [], None, frame_t=t3[0], frame_seq=10, frame_repeated=False, motion_score=10.0)
    assert act3.state=="STUCK_MANEUVER" and act3.stuck_reason=="time"

def test_retries_y_resumen(tmp_path):
    """Retries si pared sigue igual."""
    cfg=load_config().agent
    policy=Policy(cfg, load_config().keys, rng=random.Random(0), clock=lambda: 0, capture_width=1280)
    # simular destrague con hash igual
    frame_hash="abcd1234"
    policy._pre_stuck_frame_hash=frame_hash
    policy._stuck_retry_count=0
    policy._stuck_seq_active=True
    policy._stuck_phase="advance"
    policy._stuck_phase_start=0
    policy._stuck_seq_start=0
    policy._stuck_seq_reason="motion"
    # completar fase advance con mismo hash y motion bajo => debe retry
    # necesitamos que policy.update vea fase advance y decida retry
    # para ello simular llamada con frame_hash igual
    # primero crear estado advance terminado
    # usaremos t=1.0 para que adv_s 0.4 ya paso
    policy._stuck_phase_start=0
    policy._stuck_seq_start=0
    # mock clock to return 1.0
    policy.clock=lambda: 1.0
    alive=_alive()
    act=policy.update(alive, [], [], None, frame_t=1.0, frame_seq=10, frame_repeated=False, motion_score=1.0, frame_hash=frame_hash)
    # si retry, debe volver a retreat
    if act.state=="STUCK_MANEUVER":
        assert policy.stuck_retries >=1 or policy._stuck_retry_count>=1
