"""Tests frame_difference y collect_loop."""
import json
from pathlib import Path

import numpy as np
import cv2

from cs2bot.collect import frame_difference
from cs2bot.collect.collector import _extract_gsi_info, _should_save_gsi, collect_loop

def test_frame_difference_identical():
    a = np.zeros((480,640,3), dtype=np.uint8)
    b = np.zeros((480,640,3), dtype=np.uint8)
    assert frame_difference(a,b) == 0.0

def test_frame_difference_distinct():
    a = np.zeros((480,640,3), dtype=np.uint8)
    b = np.full((480,640,3), 255, dtype=np.uint8)
    diff = frame_difference(a,b)
    assert diff > 0.5  # debe ser grande
    assert 0 <= diff <= 1

def test_frame_difference_none():
    a = np.zeros((10,10,3), dtype=np.uint8)
    assert frame_difference(None, a) == 1.0
    assert frame_difference(a, None) == 1.0

# Helpers para collect

class FakeCapture:
    def __init__(self, frames):
        self.frames = list(frames)
        self.idx = 0
    def grab(self):
        if self.idx < len(self.frames):
            f = self.frames[self.idx]
            self.idx += 1
            return f
        # repetir último
        return self.frames[-1]
    def __enter__(self): return self
    def __exit__(self,*a): return False
    def close(self): pass

class FakeClock:
    def __init__(self, start=0.0, step=0.0):
        self.t = start
        self.step = step
    def __call__(self):
        cur = self.t
        self.t += self.step
        return cur
    def sleep(self, secs):
        self.t += secs

class FakeEmergency:
    def __init__(self, trigger_after=None):
        self.triggered = False
        self._calls = 0
        self.trigger_after = trigger_after
    def wait(self, timeout=None):
        self._calls += 1
        if self.trigger_after and self._calls >= self.trigger_after:
            self.triggered = True
            return True
        return False

# GSI fakes

class FakeMap:
    def __init__(self, name): self.name = name

class FakePlayerState:
    def __init__(self, health): self.health = health

class FakePlayer:
    def __init__(self, team, health):
        self.team = team
        self.state = FakePlayerState(health)

class FakeRound:
    def __init__(self, phase): self.phase = phase

class FakeState:
    def __init__(self, map_name="de_dust2", team="CT", health=100, phase="live", received_at=0.0):
        self.map = FakeMap(map_name) if map_name else None
        self.player = FakePlayer(team, health)
        self.round = FakeRound(phase)
        self.received_at = received_at

class FakeGSI:
    def __init__(self, state): self._state = state
    def latest(self): return self._state

def test_collect_respects_dedup_and_limits(tmp_path):
    a = np.zeros((100,100,3), dtype=np.uint8)
    b = np.full((100,100,3), 255, dtype=np.uint8)
    # secuencia: a, a (dup), b
    cap = FakeCapture([a,a,b,b,b])
    clk = FakeClock(start=0.0, step=0.0)
    out = tmp_path / "out"
    res = collect_loop(cap, out, interval=0.5, min_diff=0.02, max_frames=2, max_seconds=10, use_gsi=False, clock=clk, sleep=clk.sleep)
    assert res["saved"] == 2
    assert (out / "frame_000001.jpg").exists()
    assert (out / "frame_000002.jpg").exists()
    # meta
    meta = out / "meta.jsonl"
    assert meta.exists()
    lines = meta.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    for line in lines:
        entry = json.loads(line)
        assert "file" in entry and "t" in entry and "gsi" in entry
        assert entry["gsi"] is None

def test_collect_gsi_health0_not_saved(tmp_path):
    a = np.zeros((10,10,3), dtype=np.uint8)
    cap = FakeCapture([a]*5)
    clk = FakeClock(start=0.0, step=0.0)
    # GSI con health 0 -> no guarda
    state = FakeState(health=0, received_at=clk.t)
    gsi = FakeGSI(state)
    out = tmp_path / "out2"
    # si health 0, _should_save debe ser False
    assert _should_save_gsi(state, clk.t) is False
    res = collect_loop(cap, out, interval=0.1, min_diff=0.0, max_frames=5, max_seconds=1.0, use_gsi=True, gsi_server=gsi, clock=clk, sleep=clk.sleep)
    # como es GSI filtrado y nunca guarda, saved 0
    assert res["saved"] == 0
    assert res["skipped_gsi"] > 0

def test_collect_gsi_old_not_saved(tmp_path):
    a = np.zeros((10,10,3), dtype=np.uint8)
    cap = FakeCapture([a]*5)
    clk = FakeClock(start=100.0, step=0.0)
    state = FakeState(health=100, received_at=0.0)  # viejo 100s atrás
    assert _should_save_gsi(state, clk.t) is False
    gsi = FakeGSI(state)
    out = tmp_path / "out3"
    res = collect_loop(cap, out, interval=0.1, min_diff=0.0, max_frames=5, max_seconds=0.8, use_gsi=True, gsi_server=gsi, clock=clk, sleep=clk.sleep)
    assert res["saved"] == 0

def test_collect_emergency_stops(tmp_path):
    a = np.zeros((10,10,3), dtype=np.uint8)
    cap = FakeCapture([a]*10)
    clk = FakeClock(start=0.0, step=0.0)
    em = FakeEmergency(trigger_after=2)
    out = tmp_path / "out4"
    res = collect_loop(cap, out, interval=0.1, min_diff=0.0, max_frames=10, max_seconds=10, use_gsi=False, emergency=em, clock=clk, sleep=clk.sleep)
    # debe parar pronto, saved < max_frames
    assert res["saved"] < 10

def test_collect_max_seconds(tmp_path):
    a = np.zeros((10,10,3), dtype=np.uint8)
    cap = FakeCapture([a]*20)
    clk = FakeClock(start=0.0, step=0.0)
    out = tmp_path / "out5"
    res = collect_loop(cap, out, interval=0.1, min_diff=0.0, max_frames=None, max_seconds=1.2, use_gsi=False, clock=clk, sleep=clk.sleep)
    # debe parar por tiempo
    assert res["saved"] >= 1

def test_extract_gsi_info():
    state = FakeState(map_name="de_mirage", team="T", health=75, phase="freezetime", received_at=1.0)
    info = _extract_gsi_info(state)
    assert info["map"] == "de_mirage"
    assert info["team"] == "T"
    assert info["health"] == 75
    assert info["round_phase"] == "freezetime"
    assert _extract_gsi_info(None) is None

def test_should_save_gsi_menu():
    state = FakeState(map_name=None, health=100, received_at=0.0)
    assert _should_save_gsi(state, 0.5) is False
    state2 = FakeState(map_name="de_dust2", health=100, received_at=0.0)
    assert _should_save_gsi(state2, 0.5) is True
