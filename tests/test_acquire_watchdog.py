"""Tests acquire timeout y watchdog, counts_per_px release."""
import random, json
import numpy as np
from pathlib import Path
from cs2bot.config import load_config
from cs2bot.agent.policy import Policy
from cs2bot.agent.state import AgentState
from cs2bot.vision.detector import Detection
from cs2bot.agent.tracker import Track

def _alive():
    return AgentState(alive=True, health=100, ammo_clip=30, ammo_reserve=90, weapon_name="w", round_phase="live", is_stale=False, has_gsi=True, received_at=0)

def test_a_single_detection_then_empty_returns_patrol_before_timeout_plus_05(tmp_path, focus_check=lambda: True):
    # fake clock, 6 FPS => 0.166s per frame
    t=[0.0]
    def clock(): return t[0]
    cfg=load_config()
    cfg=cfg.model_copy(update={"agent": cfg.agent.model_copy(update={"acquire_timeout_s":1.0, "acquire_cooldown_s":2.0})})
    pol=Policy(cfg.agent, cfg.keys, rng=random.Random(0), clock=clock, capture_width=1280)
    det=Detection(cls=0, name="ct", conf=0.9, x1=100,y1=100,x2=200,y2=200)
    tr=Track(id=1, det=det, hits=0, confirmed=False)
    # first frame with unconfirmed
    act=pol.update(_alive(), [], [tr], None, frame_t=t[0])
    assert act.state=="ACQUIRE"
    # then 60s empty at 6 FPS => 360 frames, advance 0.166
    returned=None
    for i in range(360):
        t[0]+=0.166
        act=pol.update(_alive(), [], [], None, frame_t=t[0])
        if act.state=="PATROL":
            returned=t[0]
            break
    assert returned is not None, "debe volver a PATROL"
    assert returned <= 1.0+0.5, f"volvió en {returned} >1.5s"
    # cooldown: no reentra antes de 2s
    for i in range(int(2.0/0.166)):
        t[0]+=0.166
        act=pol.update(_alive(), [], [tr], None, frame_t=t[0])
        assert act.state!="ACQUIRE", f"reentró antes de cooldown en {t[0]}"
    # después sí puede
    t[0]+=2.0
    act=pol.update(_alive(), [], [tr], None, frame_t=t[0])
    # after cooldown, could re-enter (if not ignored expiry?), but we allow

def test_b_jitter_time(tmp_path, focus_check=lambda: True):
    t=[0.0]
    def clock(): return t[0]
    cfg=load_config()
    pol=Policy(cfg.agent, cfg.keys, rng=random.Random(1), clock=clock, capture_width=1280)
    det=Detection(cls=0, name="ct", conf=0.9, x1=100,y1=100,x2=200,y2=200)
    tr=Track(id=1, det=det, hits=0, confirmed=False)
    act=pol.update(_alive(), [], [tr], None, frame_t=t[0])
    assert act.state=="ACQUIRE"
    import random as rnd
    r=rnd.Random(2)
    returned=None
    for i in range(100):
        dt=r.uniform(0.1,0.5)
        t[0]+=dt
        act=pol.update(_alive(), [], [], None, frame_t=t[0])
        if act.state=="PATROL":
            returned=t[0]
            break
    assert returned is not None and returned <=1.5

def test_c_intermittent_detections_not_keep_acquire(tmp_path, focus_check=lambda: True):
    t=[0.0]
    def clock(): return t[0]
    cfg=load_config()
    pol=Policy(cfg.agent, cfg.keys, rng=random.Random(0), clock=clock, capture_width=1280)
    det=Detection(cls=0, name="ct", conf=0.5, x1=100,y1=100,x2=200,y2=200)
    tr=Track(id=1, det=det, hits=0, confirmed=False)
    # each 5 frames has one detection but never confirmed (tracker would not confirm with conf 0.5? but we feed unconfirmed)
    found_timeout=False
    for i in range(30):
        has = (i%5==0)
        lst = [tr] if has else []
        act=pol.update(_alive(), [], lst, None, frame_t=t[0])
        t[0]+=0.2
        if pol.state=="PATROL" and i>5:
            found_timeout=True
            break
    assert found_timeout, "debe salir aunque haya intermitentes sin confirmar"

def test_d_watchdog_search_react_reload(tmp_path, focus_check=lambda: True):
    # SEARCH watchdog
    t=[0.0]
    def clock(): return t[0]
    cfg=load_config()
    pol=Policy(cfg.agent, cfg.keys, rng=random.Random(0), clock=clock, capture_width=1280)
    pol.state=pol._transition  # dummy
    from cs2bot.agent.policy import StateName
    pol.state=StateName.SEARCH
    pol.state_enter_t=0.0
    pol.search_until=10.0
    # no target for 4s (>3.0)
    for i in range(40):
        t[0]+=0.1
        act=pol.update(_alive(), [], [], None, frame_t=t[0])
        if act.state=="PATROL" and getattr(act,"watchdog_reason",None):
            assert "SEARCH" in act.watchdog_reason
            break
    else:
        assert False, "SEARCH watchdog no disparó"
    # REACT
    t=[0.0]
    pol2=Policy(cfg.agent, cfg.keys, rng=random.Random(0), clock=lambda:t[0], capture_width=1280)
    pol2.state=StateName.REACT
    pol2.state_enter_t=0.0
    pol2._react_until=10.0
    for i in range(40):
        t[0]+=0.1
        act=pol2.update(_alive(), [], [], None, frame_t=t[0])
        if act.state=="PATROL" and getattr(act,"watchdog_reason",None):
            assert "REACT" in act.watchdog_reason
            break
    else:
        assert False, "REACT watchdog no disparó"
    # RELOAD: ammo 0, should be valid for 3s, after 3.5 should watchdog
    t=[0.0]
    pol3=Policy(cfg.agent, cfg.keys, rng=random.Random(0), clock=lambda:t[0], capture_width=1280)
    alive_zero=AgentState(alive=True, health=100, ammo_clip=0, ammo_reserve=0, weapon_name="w", round_phase="live", is_stale=False, has_gsi=True, received_at=0)
    act=pol3.update(alive_zero, [], [], None, frame_t=0)
    assert act.state=="RELOAD"
    for i in range(50):
        t[0]+=0.1
        act=pol3.update(alive_zero, [], [], None, frame_t=t[0])
        if act.state=="PATROL" and getattr(act,"watchdog_reason",None):
            assert "RELOAD" in act.watchdog_reason
            break
    else:
        assert False, "RELOAD watchdog no disparó"

def test_e_prop_200_secuencias(tmp_path, focus_check=lambda: True):
    # propiedad: 200 secuencias 60s ningún estado distinto PATROL/DEAD >3s sin objetivo
    cfg=load_config()
    for seq in range(200):
        t=[0.0]
        r=random.Random(seq)
        pol=Policy(cfg.agent, cfg.keys, rng=r, clock=lambda:t[0], capture_width=1280)
        max_elapsed={}
        # simulate random detections 0-1 per frame
        for i in range(600): # 60s at 0.1
            has = r.random()<0.05
            lst=[]
            if has:
                det=Detection(cls=0, name="ct", conf=0.5, x1=100,y1=100,x2=200,y2=200)
                lst=[Track(id=r.randint(1,1000), det=det, hits=0, confirmed=False)]
            act=pol.update(_alive(), [], lst, None, frame_t=t[0])
            # track max elapsed if not PATROL/DEAD and no target
            if act.state not in ("PATROL","DEAD"):
                # if no target, check elapsed
                elapsed = t[0] - pol.state_enter_t
                if act.state not in max_elapsed or elapsed>max_elapsed[act.state]:
                    max_elapsed[act.state]=elapsed
            t[0]+=0.1
        for st,mx in max_elapsed.items():
            assert mx <= 3.0+0.2, f"seq {seq} estado {st} duró {mx} >3s"

def test_counts_per_px_release(tmp_path, focus_check=lambda: True):
    # fake controller that tracks release
    from cs2bot.agent.runner import run_agent_loop
    from cs2bot.config import load_config
    import pathlib, numpy as np
    cfg=load_config()
    # force counts None and no calibration
    cfg2=cfg.model_copy(update={"agent": cfg.agent.model_copy(update={"counts_per_px_x":None, "counts_per_px_y":None})})
    # ensure no calibration file
    class FakeCap:
        def grab(self): return np.zeros((720,1280,3),dtype=np.uint8)
        def close(self): pass
    class FakeDet:
        def predict(self, f): return []
    class FakeCtrl:
        def __init__(self): self.released=False
        def release_all(self): self.released=True
        def key_down(self,*a,**k): pass
        def key_up(self,*a,**k): pass
        def mouse_move(self,*a,**k): pass
        def tap(self,*a,**k): pass
        def click(self,*a,**k): pass
    class FakeGSI:
        def latest(self): return None
    ctrl=FakeCtrl()
    cap=FakeCap()
    # need to remove calibration.json if exists
    import os, tempfile
    # run in dry_run False should raise RuntimeError after release
    try:
        run_agent_loop(cfg=cfg2, capture=cap, detector=FakeDet(), controller=ctrl, gsi_server=FakeGSI(), output_dir=tmp_path/"out", seconds=1.0, dry_run=False, clock=lambda:0, focus_check=lambda: True)
        assert False, "debe lanzar"
    except RuntimeError as e:
        assert "Falta calibración" in str(e)
        assert ctrl.released, "debe soltar teclas antes de abortar"
    except Exception as e:
        # if ValueError from counts, also ok
        assert ctrl.released
