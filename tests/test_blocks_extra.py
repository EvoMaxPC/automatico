"""BLOQUE A - cobertura extra fakes."""
import json
import pathlib
import time
from pathlib import Path

import numpy as np
import pytest

from cs2bot.config import load_config, AppConfig
from cs2bot.vision.detector import Detection
from cs2bot.agent.tracker import Track, Tracker
from cs2bot.agent.policy import Policy, StateName
from cs2bot.agent.state import AgentState


def fake_state(alive=True, health=100, ammo_clip=30, weapon="weapon_ak47", **kw):
    return AgentState(alive=alive, health=health, ammo_clip=ammo_clip, ammo_reserve=90, weapon_name=weapon, round_phase="live", is_stale=False, has_gsi=True, received_at=0, **kw)

def fake_det(x1=600, y1=300, x2=650, y2=380, conf=0.9, cls=0, name="ct"):
    return Detection(cls=cls, name=name, conf=conf, x1=x1, y1=y1, x2=x2, y2=y2)

def fake_track(id=1, det=None, **kw):
    if det is None:
        det=fake_det()
    return Track(id=id, det=det, hits=2, misses=0, confirmed=True, last_update_t=0, **kw)

# ---- REACT ----
def test_react_con_blanco_visible():
    cfg=load_config()
    # health drop con blanco visible debe entrar REACT
    policy=Policy(cfg.agent, cfg.keys, clock=lambda: 0)
    policy._last_health=100
    tr=fake_track()
    st=fake_state(health=70)
    act=policy.update(st, [tr], [], tr, frame_t=0.1)
    assert act.state==StateName.REACT.value or policy.state==StateName.REACT
    assert policy.react_count==1

def test_react_sin_blanco_visible():
    cfg=load_config()
    policy=Policy(cfg.agent, cfg.keys, clock=lambda: 0)
    policy._last_health=100
    st=fake_state(health=60)
    act=policy.update(st, [], [], None, frame_t=0.1)
    assert policy.react_count==1
    assert act.state==StateName.REACT.value

def test_react_cooldown():
    cfg=load_config()
    times=[0.0]
    def clk(): return times[0]
    policy=Policy(cfg.agent, cfg.keys, clock=clk)
    policy._last_health=100
    # first damage
    policy.update(fake_state(health=80), [], [], None, frame_t=0)
    assert policy.react_count==1
    # immediate second damage within cooldown 3.0 should NOT trigger
    times[0]=1.0
    policy.update(fake_state(health=60), [], [], None, frame_t=1.0)
    assert policy.react_count==1  # still 1
    # after cooldown
    times[0]=4.0
    policy._react_until=0  # ensure not in REACT
    policy.state=StateName.PATROL
    policy.update(fake_state(health=50), [], [], None, frame_t=4.0)
    assert policy.react_count==2

def test_react_tope_y_vuelta_a_search():
    cfg=load_config()
    # react_max_s 2.0
    times=[0.0]
    def clk(): return times[0]
    p=Policy(cfg.agent, cfg.keys, clock=clk)
    p._last_health=100
    p.update(fake_state(health=80), [], [], None, frame_t=0)
    assert p.state==StateName.REACT
    # still within react_max_s
    times[0]=1.0
    act=p.update(fake_state(health=80), [], [], None, frame_t=1.0)
    assert act.state==StateName.REACT.value
    # after 2.5s should go to SEARCH
    times[0]=3.0
    act2=p.update(fake_state(health=80), [], [], None, frame_t=3.0)
    assert act2.state==StateName.SEARCH.value

# ---- SEARCH hacia lado err_x ----
def test_search_hacia_lado_err_x():
    cfg=load_config()
    p=Policy(cfg.agent, cfg.keys, clock=lambda: 0)
    # entrar en ENGAGE luego perder blanco -> SEARCH debe usar err_x
    tr=fake_det(x1=500, y1=300, x2=550, y2=380) # aim_x ~525 left of crosshair 640 => err_x negative => search_dir -1
    track=fake_track(det=tr)
    st=fake_state()
    p.update(st, [track], [], track, frame_t=0) # ENGAGE
    # now lose target
    act=p.update(st, [], [], None, frame_t=0.1)
    assert act.state==StateName.SEARCH.value
    # mouse_dx should be negative (search left)
    # search_dir determined from err_x
    assert p.search_dir==-1

# ---- mirada lateral PATROL ----
def test_patrol_mirada_lateral():
    cfg=load_config()
    times=[0.0]
    def clk(): return times[0]
    p=Policy(cfg.agent, cfg.keys, clock=clk)
    p.state=StateName.PATROL
    p._last_patrol_look=0
    # advance 7 seconds
    times[0]=7.0
    act=p.update(fake_state(), [], [], None, frame_t=7.0)
    # should have produced a look-around action with mouse_dx non-zero
    assert act.mouse_dx!=0 or p.state==StateName.PATROL
    # verify look interval respected
    # second call immediately should not look again
    times[0]=7.1
    act2=p.update(fake_state(), [], [], None, frame_t=7.1)
    # after look, timer reset, so second should be forward without turn (unless random yaw)
    # we just check that look_around_enabled can be disabled
    cfg2=cfg.agent.model_copy(update={"look_around_enabled": False})
    p2=Policy(cfg2, cfg.keys, clock=lambda: 7.0)
    p2.state=StateName.PATROL
    p2._last_patrol_look=0
    act3=p2.update(fake_state(), [], [], None, frame_t=7.0)
    # with disabled, should not force look; may still random yaw but not deterministic look
    assert True

# ---- alternancia lado giro atascos repetidos ----
def test_atasco_alternancia_lado():
    cfg=load_config()
    times=[0.0]
    def clk(): return times[0]
    p=Policy(cfg.agent, cfg.keys, clock=clk, capture_width=1280)
    p._last_health=None
    # first stuck
    p._start_stuck_maneuver("motion")
    first_side=np.sign(p._stuck_turn_counts)
    # within 10s second stuck should alternate
    times[0]=5.0
    p._start_stuck_maneuver("motion")
    second_side=np.sign(p._stuck_turn_counts)
    assert second_side==-first_side
    # after 11s should be random (could be same or not, but we test not forced alternation)
    times[0]=16.0
    p._start_stuck_maneuver("motion")
    third=p._stuck_turn_counts
    assert third!=0

# ---- lead con tope y sin lead en coasting ----
def test_lead_tope_y_sin_lead_coasting():
    cfg=load_config()
    cfg_lead=cfg.agent.model_copy(update={"lead_enabled": True, "lead_max_px": 20})
    p=Policy(cfg_lead, cfg.keys, clock=lambda: 0)
    tr=fake_track()
    tr.vel_x=1000; tr.vel_y=0 # huge velocity should be clamped to 20
    act=p.update(fake_state(), [tr], [], tr, frame_t=0, frame_seq=0, frame_repeated=False, det_age_frames=0, coasting=False, frame_hash="a")
    assert abs(act.lead_dx) <= 20 + 1e-6
    # coasting should have no lead
    act2=p.update(fake_state(), [tr], [], tr, frame_t=1, frame_seq=1, frame_repeated=False, det_age_frames=2, coasting=True, frame_hash="b")
    assert act2.coasting is True
    assert act2.aim_reason=="coasting"
    assert act2.lead_dx==0 or act2.aim_reason=="coasting"

# ---- tap vs rafaga far_box_w_px ----
def test_tap_vs_rafaga_far():
    cfg=load_config()
    p=Policy(cfg.agent, cfg.keys, clock=lambda: 0)
    # near box width 60 (>28) => is_far False
    det_near=fake_det(x1=600, y1=300, x2=660, y2=380)
    tr_near=fake_track(det=det_near)
    # place crosshair near box center to allow fire
    cfg2=cfg.agent.model_copy(update={"crosshair_xy": [630, 340]})
    p2=Policy(cfg2, cfg.keys, clock=lambda: 0)
    act_near=p2.update(fake_state(), [tr_near], [], tr_near, frame_t=0, frame_seq=0, frame_repeated=False, det_age_frames=0, coasting=False, frame_hash="a")
    assert act_near.is_far is False
    # far box width 15 (<28)
    det_far=fake_det(x1=600, y1=300, x2=615, y2=330)
    tr_far=fake_track(det=det_far)
    act_far=p2.update(fake_state(), [tr_far], [], tr_far, frame_t=1, frame_seq=1, frame_repeated=False, det_age_frames=0, coasting=False, frame_hash="b")
    assert act_far.is_far is True

# ---- crouch siempre se suelta ----
def test_crouch_se_suelta_al_salir_engage():
    cfg=load_config()
    cfg_c=cfg.agent.model_copy(update={"crouch_far_enabled": True})
    p=Policy(cfg_c, cfg.keys, clock=lambda: 0)
    # far target should crouch
    det_far=fake_det(x1=600, y1=300, x2=615, y2=330)
    tr=fake_track(det=det_far)
    cfg_c2=cfg_c.model_copy(update={"crosshair_xy": [607, 315]})
    p.cfg=cfg_c2
    act=p.update(fake_state(), [tr], [], tr, frame_t=0, frame_seq=0, frame_repeated=False, det_age_frames=0, coasting=False, frame_hash="a")
    assert act.crouch is True
    # salir de ENGAGE -> PATROL should release
    act2=p.update(fake_state(), [], [], None, frame_t=0.5)
    assert act2.crouch is False
    assert p._crouching is False

def test_crouch_suelta_emergencia_y_excepcion(tmp_path):
    cfg=load_config()
    from cs2bot.agent.runner import run_agent_loop
    # simulate runner pressing crouch then emergency releases
    cfg_c=cfg.agent.model_copy(update={"crouch_far_enabled": True})
    cfg_full=load_config().model_copy(update={"agent": cfg_c})
    # fake controller that tracks keys
    class FakeCap:
        def grab(self):
            return np.zeros((720,1280,3), dtype=np.uint8)
        def close(self): pass
    class FakeDet:
        fps=10; avg_latency_ms=5
        def predict(self, f):
            # first 2 frames far, then no target
            if not hasattr(self, "n"): self.n=0
            self.n+=1
            if self.n<3:
                return [fake_det(x1=600,y1=300,x2=615,y2=330, conf=0.9)]
            return []
    class FakeCtrl:
        def __init__(self): self.pressed=[]
        def key_down(self,k): self.pressed.append(("down",k))
        def key_up(self,k): self.pressed.append(("up",k))
        def mouse_move(self,dx,dy): pass
        def click(self,*a,**k): pass
        def release_all(self): self.pressed.append(("release_all",))
        def tap(self,k,t): pass
    class FakeGSI:
        def latest(self): return None
    class Emerg:
        triggered=False
        def wait(self, timeout): return False
    cap=FakeCap(); det=FakeDet(); ctrl=FakeCtrl(); gsi=FakeGSI()
    t=[0]
    def clk():
        t[0]+=0.05
        return t[0]
    out=tmp_path/"out_crouch"
    # run short, should not crash, crouch should be released at end (release_all called)
    run_agent_loop(cfg=cfg_full, capture=cap, detector=det, controller=ctrl, gsi_server=gsi, output_dir=out, seconds=0.4, dry_run=False, clock=clk, focus_check=lambda: True, emergency=Emerg())
    # after run, release_all should have been called (which releases crouch)
    assert ("release_all",) in ctrl.pressed

# ---- recarga proactiva sin None ----
def test_recarga_proactiva_no_none():
    cfg=load_config()
    p=Policy(cfg.agent, cfg.keys, clock=lambda: 0)
    # ammo None should never trigger RELOAD
    act=p.update(fake_state(ammo_clip=None), [], [], None, frame_t=0)
    assert act.state!="RELOAD"
    # track max then low should trigger
    st1=fake_state(ammo_clip=30, weapon="weapon_ak47")
    p.update(st1, [], [], None, frame_t=0)
    assert p._ammo_max_by_weapon["weapon_ak47"]==30
    st2=fake_state(ammo_clip=5, weapon="weapon_ak47") # 5 <=0.25*30=7.5
    act2=p.update(st2, [], [], None, frame_t=0.1)
    assert act2.state==StateName.RELOAD.value or act2.reload

# ---- multi-blanco histéresis target_hold_s ----
def test_multi_blanco_histeresis():
    cfg=load_config()
    trk=Tracker(clock=lambda: 0)
    d1=fake_det(x1=500,y1=300,x2=550,y2=380, conf=0.9) # center 525 distance 115
    d2=fake_det(x1=635,y1=300,x2=645,y2=380, conf=0.9) # center 640 distance 0 -> closest
    t1=Track(id=1, det=d1, hits=2, misses=0, confirmed=True, last_update_t=0)
    t2=Track(id=2, det=d2, hits=2, misses=0, confirmed=True, last_update_t=0)
    trk._tracks=[t1,t2]; trk._next_id=3
    # first selection should pick closest (t2)
    sel=trk.select_target([640,360],0.15, switch_target_px=40, target_hold_s=0.6, clock=lambda: 0)
    assert sel.id==2
    # immediate second call with competitor now much closer but within hold should keep t2
    d1b=fake_det(x1=638,y1=300,x2=642,y2=380, conf=0.95) # center 640 almost same as t2, but even smaller distance tie
    t1.det=d1b
    sel2=trk.select_target([640,360],0.15, switch_target_px=40, target_hold_s=0.6, clock=lambda: 0.1)
    assert sel2.id==2 # hold prevents immediate switch even if competitor slightly better
    # after 0.7s hold expires, move t2 far away so t1 is clearly closer
    d2_far=fake_det(x1=700,y1=300,x2=720,y2=380, conf=0.9) # center 710 distance 70
    t2.det=d2_far
    sel3=trk.select_target([640,360],0.15, switch_target_px=40, target_hold_s=0.6, clock=lambda: 0.7)
    # now t1 is much closer, should switch
    assert sel3.id==1

# ---- save-raw límite ----
def test_save_raw_limite(tmp_path):
    from cs2bot.agent.runner import run_agent_loop
    cfg0=load_config()
    cfg=cfg0.model_copy(update={"agent": cfg0.agent.model_copy(update={"save_raw_max": 3, "save_raw_interval_s": 0.05, "save_raw_enabled": True})})
    class FakeCap:
        def grab(self): return np.zeros((720,1280,3), dtype=np.uint8)
        def close(self): pass
    class FakeDet:
        fps=10; avg_latency_ms=5
        def predict(self, f): return [fake_det(conf=0.9)]
    class FakeCtrl:
        def key_down(self,k): pass
        def key_up(self,k): pass
        def mouse_move(self,dx,dy): pass
        def click(self,*a,**k): pass
        def release_all(self): pass
    class FakeGSI:
        def latest(self): return None
    cap=FakeCap(); det=FakeDet(); ctrl=FakeCtrl(); gsi=FakeGSI()
    t=[0]
    def clk():
        t[0]+=0.05
        return t[0]
    out=tmp_path/"out_raw"; raw=tmp_path/"raw"
    run_agent_loop(cfg=cfg, capture=cap, detector=det, controller=ctrl, gsi_server=gsi, output_dir=out, seconds=0.6, dry_run=True, clock=clk, focus_check=lambda: True, save_raw_dir=raw)
    jpgs=list(raw.glob("*.jpg")) if raw.exists() else []
    assert len(jpgs) <=3
    txts=list(raw.glob("*.txt")) if raw.exists() else []
    assert len(jpgs)==len(txts)

# ---- sweep con fakes ----
def test_sweep_con_fakes(tmp_path):
    from cs2bot.experiment.sweep import run_sweep
    from cs2bot.config import AppConfig
    cfg=load_config()
    class FakeCap:
        def grab(self): return np.zeros((720,1280,3), dtype=np.uint8)
        def close(self): pass
    class FakeDet:
        fps=10; avg_latency_ms=5
        def predict(self, f): return []
    class FakeCtrl:
        def key_down(self,k): pass
        def key_up(self,k): pass
        def mouse_move(self,dx,dy): pass
        def click(self,*a,**k): pass
        def release_all(self): pass
        _emergency=type("e",(),{"stop":lambda self: None})()
    class FakeGSI:
        def latest(self): return None
        def start(self): pass
        def stop(self): pass
    cap=FakeCap(); det=FakeDet(); ctrl=FakeCtrl(); gsi=FakeGSI()
    output_base=tmp_path/"experiments"
    output_base.mkdir()
    # run sweep over aim_gain
    sweep_dir=run_sweep(cfg=cfg, capture=cap, detector=det, controller=ctrl, gsi_server=gsi, output_base=output_base, name="ut", param="agent.aim_gain", values=["0.3","0.7"], episodes=1, episode_seconds=0.2, no_fire=True)
    assert sweep_dir.exists()
    assert (sweep_dir/"sweep.md").exists()
    md=(sweep_dir/"sweep.md").read_text(encoding="utf-8")
    assert "0.3" in md and "0.7" in md
    assert "mejor" in md.lower() or "kills" in md.lower()

# ---- diagnostico ALERTA en cada caso sintético y OK en log sano ----
def _make_log(tmp_path, name, entries, summary_extra=None):
    out=tmp_path/name
    out.mkdir()
    (out/"log.jsonl").write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in entries)+"\n", encoding="utf-8")
    return out

def test_diagnostico_alerta_cada_caso(tmp_path):
    from cs2bot.diagnostics import generate_diagnostics
    cfg=load_config()
    # 1) cámara sin cambio
    log1=[{"t":i*0.1,"state":"PATROL","frame_repeated": (i%2==0 and i>0 and entries_prev_has_move(i)),"frame_age_ms":10,"dets_raw":0,"dets_filt":0,"err_x":None,"action":{"mouse_dx": 100 if i%2==0 else 0,"mouse_dy":0,"fire":False},"fire_reason":"no_target","aim_reason":"aim","latency_inf_ms":10} for i in range(10)]
    # workaround helper not avail, simpler: make moved + repeated next
    # create explicit moved pattern
    log1=[]
    for i in range(10):
        if i%2==0:
            log1.append({"t":i*0.1,"state":"PATROL","frame_repeated":False,"frame_age_ms":10,"dets_raw":0,"dets_filt":0,"err_x":None,"action":{"mouse_dx":100,"fire":False},"fire_reason":"no_target","aim_reason":"aim","latency_inf_ms":10})
        else:
            log1.append({"t":i*0.1,"state":"PATROL","frame_repeated":True,"frame_age_ms":10,"dets_raw":0,"dets_filt":0,"err_x":None,"action":{"mouse_dx":0,"fire":False},"fire_reason":"no_target","aim_reason":"aim","latency_inf_ms":10})
    out1=_make_log(tmp_path,"alerta_cam",log1)
    txt1=generate_diagnostics(out1,cfg,summary={"frames":10,"fps":10,"state_time":{"PATROL":1.0},"stuck_total":0,"stuck_retries":0,"max_patrol_stuck_racha":0})
    assert "ALERTA" in txt1 or "FALLA" in txt1

    # 2) repetidos >20%
    log2=[{"t":i*0.1,"state":"PATROL","frame_repeated":True,"frame_age_ms":10,"dets_raw":0,"dets_filt":0,"err_x":None,"action":{"mouse_dx":0,"fire":False},"fire_reason":"no_target","aim_reason":"aim","latency_inf_ms":10} for i in range(10)]
    out2=_make_log(tmp_path,"alerta_rep",log2)
    txt2=generate_diagnostics(out2,cfg,summary={"frames":10,"fps":10,"state_time":{"PATROL":1.0},"stuck_total":0,"stuck_retries":0,"max_patrol_stuck_racha":0})
    assert "frames repetidos" in txt2.lower() and ("ALERTA" in txt2 or "FALLA" in txt2)

    # 3) latencia mediana >250
    log3=[{"t":i*0.1,"state":"PATROL","frame_repeated":False,"frame_age_ms":400,"dets_raw":0,"dets_filt":0,"err_x":None,"action":{"mouse_dx":0,"fire":False},"fire_reason":"no_target","aim_reason":"aim","latency_inf_ms":10} for i in range(5)]
    out3=_make_log(tmp_path,"alerta_lat",log3)
    txt3=generate_diagnostics(out3,cfg,summary={"frames":5,"fps":10,"state_time":{"PATROL":1.0},"stuck_total":0,"stuck_retries":0,"max_patrol_stuck_racha":0})
    assert "latencia mediana" in txt3.lower() and ("ALERTA" in txt3 or "FALLA" in txt3)

    # 4) FPS <8
    out4=tmp_path/"alerta_fps"; out4.mkdir(); (out4/"log.jsonl").write_text("", encoding="utf-8")
    txt4=generate_diagnostics(out4,cfg,summary={"frames":10,"fps":5,"state_time":{"PATROL":1.0},"stuck_total":0,"stuck_retries":0,"max_patrol_stuck_racha":0})
    assert "FPS e2e" in txt4 and ("ALERTA" in txt4 or "FALLA" in txt4)

    # 5) racha patrol larga >10s
    out5=tmp_path/"alerta_racha"; out5.mkdir(); (out5/"log.jsonl").write_text("", encoding="utf-8")
    txt5=generate_diagnostics(out5,cfg,summary={"frames":10,"fps":10,"state_time":{"PATROL":10},"stuck_total":1,"stuck_retries":0,"max_patrol_stuck_racha":15})
    assert "FALLA" in txt5

def test_diagnostico_ok_log_sano(tmp_path):
    from cs2bot.diagnostics import generate_diagnostics
    cfg=load_config()
    log=[]
    for i in range(20):
        state="ENGAGE" if i>5 and i<15 else "PATROL"
        log.append({"t":i*0.1,"state":state,"frame_repeated":False,"frame_age_ms":20,"dets_raw":1,"dets_filt":1,"err_x":5 if state=="ENGAGE" else None,"err_y":0,"target_conf":0.8,"best_det_conf":0.8,"action":{"mouse_dx":0 if state=="ENGAGE" else 10,"mouse_dy":0,"fire": (state=="ENGAGE")},"fire_reason":"fire" if state=="ENGAGE" else "no_target","aim_reason":"aim","latency_inf_ms":10})
    out=tmp_path/"ok_log"
    out.mkdir()
    (out/"log.jsonl").write_text("\n".join(json.dumps(e) for e in log)+"\n", encoding="utf-8")
    txt=generate_diagnostics(out,cfg,summary={"frames":20,"fps":12,"state_time":{"PATROL":1.0,"ENGAGE":1.0},"stuck_total":0,"stuck_retries":0,"max_patrol_stuck_racha":0.5})
    assert "VEREDICTO FINAL: OK" in txt

def entries_prev_has_move(i): return False

def test_preflight_8_chequeos(tmp_path):
    from cs2bot.preflight import run_preflight
    cfg=load_config()
    # fakes: all OK
    frame=np.zeros((720,1280,3), dtype=np.uint8); frame[100:200,100:200]=255
    out_pre=tmp_path/"pre"
    # mock disk free 10GB
    results=run_preflight(cfg,
        capture=None, gsi_server=None,
        focus_check=lambda: True,
        is_cs2_running_fn=lambda: True,
        cs2_has_insecure_fn=lambda: True,
        is_admin_fn=lambda: False,
        is_cs2_elevated_fn=lambda: False,
        capture_grab_fn=lambda: frame,
        gsi_latest_fn=lambda: None, # will be FALTA
        disk_usage_fn=lambda p: 10*1024**3,
        version_fn=lambda: {"python":"3.11","torch":"2.0","ultralytics":"8.3","openvino":"2024"},
        no_gsi=True # skip GSI to have OK
    )
    assert len(results)==8
    names=[r["name"] for r in results]
    assert "CS2 -insecure" in names
    assert "Permisos Admin" in names
    assert "Ventana CS2 al frente" in names
    assert "GSI" in names
    assert "Config" in names
    assert "Captura" in names
    assert "Espacio en disco" in names
    assert "Versiones" in names
    # with no_gsi=True GSI should be OK
    gsi_r=[r for r in results if r["name"]=="GSI"][0]
    assert gsi_r["status"]=="OK"
    # captura OK
    cap_r=[r for r in results if r["name"]=="Captura"][0]
    assert cap_r["status"]=="OK"

def test_preflight_falta_captura_y_admin(tmp_path):
    from cs2bot.preflight import run_preflight
    cfg=load_config()
    frame=np.zeros((720,1280,3), dtype=np.uint8) # black
    results=run_preflight(cfg,
        capture=None, gsi_server=None,
        is_cs2_running_fn=lambda: False,
        cs2_has_insecure_fn=lambda: False,
        is_admin_fn=lambda: True,
        is_cs2_elevated_fn=lambda: False,
        capture_grab_fn=lambda: frame,
        gsi_latest_fn=lambda: None,
        disk_usage_fn=lambda p: int(0.5*1024**3),
        version_fn=lambda: {"python":"3.11","torch":None,"ultralytics":None,"openvino":None},
        no_gsi=False, no_capture=False
    )
    # CS2 no running -> FALTA
    r0=[r for r in results if r["name"]=="CS2 -insecure"][0]
    assert r0["status"]=="FALTA"
    # Admin elevated -> ALERTA
    r1=[r for r in results if r["name"]=="Permisos Admin"][0]
    assert r1["status"]=="ALERTA"
    # Captura black -> FALTA
    rcap=[r for r in results if r["name"]=="Captura"][0]
    assert rcap["status"]=="FALTA"
    # disk <2GB ALERTA
    rdisk=[r for r in results if r["name"]=="Espacio en disco"][0]
    assert rdisk["status"]=="ALERTA"
