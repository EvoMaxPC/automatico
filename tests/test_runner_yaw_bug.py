# -*- coding: utf-8 -*-
"""Regresion bug yaw: prev_frame se pisaba antes de estimate_yaw_deg."""
import numpy as np
import cv2
import json
from pathlib import Path

from cs2bot.config import load_config
from cs2bot.agent.runner import run_agent_loop

class FakeCaptureSeq:
    def __init__(self, frames):
        self.frames = frames
        self.idx = 0
    def grab(self):
        f = self.frames[self.idx % len(self.frames)]
        self.idx += 1
        return f
    def close(self):
        pass

class FakeDetectorEmpty:
    def predict(self, frame):
        return []

class FakeController:
    def __init__(self):
        self.events=[]
    def key_down(self,n): self.events.append(("key_down",n))
    def key_up(self,n): self.events.append(("key_up",n))
    def tap(self,n,duration=0.05): self.events.append(("tap",n))
    def mouse_move(self,dx,dy,allow_large=False): self.events.append(("mouse_move",(dx,dy)))
    def click(self,b="left",duration=0.05): self.events.append(("click",b))
    def release_all(self): self.events.append(("release_all",None))

class FakeGSI:
    def latest(self):
        return None

class FakeEmergency:
    triggered=False
    def wait(self, timeout=0): return False

def _make_frame(seed=0, w=1280,h=720):
    rng=np.random.RandomState(seed)
    return rng.randint(0,255,(h,w,3),dtype=np.uint8)

def test_prev_frame_es_tick_anterior(monkeypatch, tmp_path):
    cfg=load_config()
    f0=_make_frame(seed=0)
    f1=_make_frame(seed=1)
    f2=_make_frame(seed=2)
    frames=[f0,f1,f2,f1,f0,f1,f2]

    class FakeCaptureThread:
        def __init__(self, capture, clock=None):
            self.capture=capture
            self._fid=0
            self._frame=None
        def start(self): pass
        def stop(self): pass
        @property
        def fps(self): return 30.0
        def get_latest(self):
            # devolver siguiente frame en orden, sin saltos
            f=self.capture.grab()
            self._fid+=1
            import time as _t
            return f, _t.monotonic(), self._fid

    monkeypatch.setattr("cs2bot.agent.runner.CaptureThread", FakeCaptureThread)
    cap=FakeCaptureSeq(frames)
    calls=[]
    def spy(prev,curr,cpx,fov,w,ignore_zones=None):
        calls.append((prev.copy() if hasattr(prev,"copy") else prev, curr.copy() if hasattr(curr,"copy") else curr))
        return (1.0,0.9)
    monkeypatch.setattr("cs2bot.agent.vision_yaw.estimate_yaw_deg", spy)
    monkeypatch.setattr("cs2bot.agent.calibration.resolve_counts_per_px", lambda cfg: (4.0,4.0))
    import time as _time
    def clock():
        return _time.monotonic()
    out=tmp_path/"out"
    run_agent_loop(cfg=cfg, capture=cap, detector=FakeDetectorEmpty(), controller=FakeController(), gsi_server=FakeGSI(), output_dir=out, seconds=0.6, dry_run=True, emergency=FakeEmergency(), clock=clock, focus_check=lambda: True)
    assert len(calls)>=2, f"esperaba >=2 llamadas, got {len(calls)}"
    for prev,curr in calls:
        assert not np.array_equal(prev, curr), "prev_frame == curr_frame bug no corregido"

def test_vision_yaw_no_cero_con_desplazamiento(monkeypatch, tmp_path):
    cfg=load_config()
    f0=_make_frame(seed=10)
    f1=np.roll(f0, shift=40, axis=1)
    frames=[f0,f1,f0,f1,f0,f1,f0,f1]

    class FakeCaptureThread:
        def __init__(self, capture, clock=None):
            self.capture=capture
            self._fid=0
        def start(self): pass
        def stop(self): pass
        @property
        def fps(self): return 30.0
        def get_latest(self):
            f=self.capture.grab()
            self._fid+=1
            import time as _t
            return f, _t.monotonic(), self._fid

    monkeypatch.setattr("cs2bot.agent.runner.CaptureThread", FakeCaptureThread)
    cap=FakeCaptureSeq(frames)
    monkeypatch.setattr("cs2bot.agent.calibration.resolve_counts_per_px", lambda cfg: (4.0,4.0))
    import time as _time
    def clock():
        return _time.monotonic()
    out=tmp_path/"out2"
    run_agent_loop(cfg=cfg, capture=cap, detector=FakeDetectorEmpty(), controller=FakeController(), gsi_server=FakeGSI(), output_dir=out, seconds=0.7, dry_run=True, emergency=FakeEmergency(), clock=clock, focus_check=lambda: True)
    lp=out/"log.jsonl"
    assert lp.exists()
    vals=[]
    for line in lp.read_text(encoding="utf-8").splitlines():
        try:
            e=json.loads(line)
            v=e.get("turn_deg_measured")
            if v is not None:
                vals.append(float(v))
        except Exception:
            continue
    assert len(vals)>0, "debe haber al menos un turn_deg_measured"
    assert any(abs(x)>0.1 for x in vals), f"vision_yaw siempre 0, vals {vals[:5]}"
