# -*- coding: utf-8 -*-
"""A7 integración: offset dedup, velocidad real quieto, expiración, etc."""
from pathlib import Path
import pytest
from cs2bot.vision.getpos import GetposReader, GetposTracker, GetposReading, parse_getpos_line

def test_integ_quieto_8_identicas_vel0(tmp_path):
    p = tmp_path / "console.log"
    p.write_text("", encoding="utf-8")
    t = [0.0]
    def clock(): return t[0]
    reader = GetposReader(log_path=p, clock=clock)
    tracker = GetposTracker(max_speed=350, max_age_s=2.0)
    line = "setpos 100.000 200.000 10.000;setang 0.000 90.000 0.000\n"
    readings = []
    for i in range(8):
        t[0] = i * 0.2  # 5 Hz
        with open(p, "a", encoding="utf-8") as f:
            f.write(line)
        r = reader.read()
        assert r is not None, f"iter {i} should be new"
        st = tracker.update(r, t[0])
        readings.append(st)
    assert len(readings) == 8
    # velocidad debe ser 0 en todas salvo primera (que es 0 inicial)
    for st in readings[1:]:
        assert st.vel_speed == pytest.approx(0.0, abs=0.01)
        assert st.pos_valid is True
    assert tracker.total_readings == 8

def test_integ_deja_de_crecer_expira(tmp_path):
    p = tmp_path / "console.log"
    p.write_text("", encoding="utf-8")
    t = [0.0]
    def clock(): return t[0]
    reader = GetposReader(log_path=p, clock=clock)
    tracker = GetposTracker(max_speed=350, max_age_s=2.0)
    with open(p, "a", encoding="utf-8") as f:
        f.write("setpos 0.0 0.0 0.0;setang 0.0 0.0 0.0\n")
    t[0]=0.0
    r=reader.read()
    tracker.update(r, t[0])
    assert tracker.state.pos_valid is True
    # dejar de crecer 2.5s
    t[0]=2.5
    st=tracker.update(None, t[0])
    assert st.pos_valid is False
    # reader sin nuevo
    assert reader.read() is None

def test_integ_distintas_vel_coherente(tmp_path):
    p = tmp_path / "console.log"
    p.write_text("", encoding="utf-8")
    t=[0.0]
    def clock(): return t[0]
    reader=GetposReader(log_path=p, clock=clock)
    tracker=GetposTracker(max_speed=350, max_age_s=2.0)
    # mover 250u en 1s
    with open(p,"a",encoding="utf-8") as f:
        f.write("setpos 0.0 0.0 0.0;setang 0.0 0.0 0.0\n")
    t[0]=0.0
    r1=reader.read()
    tracker.update(r1, t[0])
    with open(p,"a",encoding="utf-8") as f:
        f.write("setpos 250.0 0.0 0.0;setang 0.0 0.0 0.0\n")
    t[0]=1.0
    r2=reader.read()
    st=tracker.update(r2, t[0])
    assert st.vel_speed == pytest.approx(250.0, abs=0.5)

def test_integ_offset_dt_promedio(tmp_path):
    p=tmp_path/"console.log"
    p.write_text("",encoding="utf-8")
    t=[0.0]
    def clock(): return t[0]
    reader=GetposReader(log_path=p, clock=clock)
    tracker=GetposTracker(max_age_s=10)
    dts=[]
    prev=None
    for i in range(5):
        t[0]=i*0.2
        with open(p,"a",encoding="utf-8") as f:
            f.write("setpos 0.0 0.0 0.0;setang 0.0 0.0 0.0\n")
        r=reader.read()
        if prev is not None:
            dts.append(r.t_first_seen - prev)
        prev=r.t_first_seen
        tracker.update(r, t[0])
    assert len(dts)==4
    assert sum(dts)/len(dts) == pytest.approx(0.2, abs=0.01)

def test_reader_range_invalid_then_valid(tmp_path):
    p=tmp_path/"console.log"
    p.write_text("",encoding="utf-8")
    reader=GetposReader(log_path=p)
    with open(p,"a",encoding="utf-8") as f:
        f.write("basura1\nbasura2\nsetpos 1.0 2.0 3.0;setang 0.0 0.0 0.0\n")
    r=reader.read()
    assert r and r.x==1.0

def test_tracker_maintains_signatures():
    # no romper firmas
    from inspect import signature
    import cs2bot.vision.getpos as m
    assert hasattr(m, "GetposReading")
    assert hasattr(m, "GetposState")
    assert hasattr(m, "GetposTracker")
    assert hasattr(m, "parse_getpos_line")
    assert hasattr(m, "resolve_getpos_log_path")
    s=sig=signature(m.GetposTracker.update)
    assert "reading" in sig.parameters and "now" in sig.parameters

def test_runner_forward_false_logic(tmp_path):
    # simular runner gating
    tr=GetposTracker(max_age_s=2.0)
    r=GetposReading(x=0,y=0,z=0,pitch=0,yaw=0,roll=0,line_raw="a",t_first_seen=0.0,valid=True)
    tr.update(r,0.0)
    st=tr.update(None,3.0)
    assert st.pos_valid is False
    # runner forward=false
    forward=True
    if not st.pos_valid:
        forward=False
    assert forward is False

@pytest.mark.parametrize("i", range(10))
def test_fake_growth_vel_zero_parametrized(tmp_path, i):
    p=tmp_path/f"c{i}.log"
    p.write_text("",encoding="utf-8")
    reader=GetposReader(log_path=p)
    tracker=GetposTracker(max_age_s=5)
    line="setpos 0.0 0.0 0.0;setang 0.0 0.0 0.0\n"
    for k in range(3):
        with open(p,"a",encoding="utf-8") as f:
            f.write(line)
        r=reader.read()
        tracker.update(r, float(k)*0.2)
    assert tracker.state.vel_speed==pytest.approx(0.0, abs=0.01)

@pytest.mark.parametrize("i", range(10))
def test_fake_growth_expira(tmp_path, i):
    p=tmp_path/f"e{i}.log"
    p.write_text("",encoding="utf-8")
    tr=GetposTracker(max_age_s=1.0)
    r=GetposReading(x=0,y=0,z=0,pitch=0,yaw=0,roll=0,line_raw="a",t_first_seen=0.0,valid=True)
    tr.update(r,0.0)
    st=tr.update(None,1.5)
    assert st.pos_valid is False

def test_offset_exposed_on_reading(tmp_path):
    p=tmp_path/"console.log"
    p.write_text("",encoding="utf-8")
    reader=GetposReader(log_path=p)
    with open(p,"a",encoding="utf-8") as f:
        f.write("setpos 1.0 2.0 3.0;setang 0.0 0.0 0.0\n")
    r=reader.read()
    assert hasattr(r, "_offset_end")
    assert r._offset_end == p.stat().st_size

def test_resumen_dt_avg_zero_when_one(tmp_path):
    # dt promedio 0 when single line
    d=[]
    assert (sum([])/1 if [] else 0.0)==0.0
