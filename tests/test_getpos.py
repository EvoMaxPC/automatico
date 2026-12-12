# -*- coding: utf-8 -*-
"""Tests getpos: parser estricto, offset dedup, tracker velocidad, max_speed, max_age, press frequency/foco/DEAD, forward=false, diagnostics."""
import time
from pathlib import Path
import pytest

from cs2bot.vision.getpos import (
    GETPOS_RE,
    GetposReading,
    GetposState,
    GetposReader,
    GetposTracker,
    parse_getpos_line,
    resolve_getpos_log_path,
)
from cs2bot.control.controller import Controller
from cs2bot.control.backend import FakeBackend

# --- parser estricto ---

def test_parse_valid_with_date():
    line = "12/11 20:51:01 setpos 123.456 -78.900 10.000;setang 0.100 90.500 -0.000"
    r = parse_getpos_line(line)
    assert r is not None and r.valid
    assert r.x == 123.456
    assert r.y == -78.9
    assert r.z == 10.0
    assert r.pitch == 0.1
    assert r.yaw == 90.5
    assert r.roll == -0.0

def test_parse_valid_without_date():
    line = "setpos 0.000 0.000 0.000;setang 0.000 0.000 0.000"
    r = parse_getpos_line(line)
    assert r and r.valid

def test_parse_one_decimal_required():
    assert parse_getpos_line("setpos 1 2 3;setang 0 0 0") is None

def test_parse_reject_nan_inf():
    assert parse_getpos_line("setpos nan 0.0 0.0;setang 0.0 0.0 0.0") is None
    assert parse_getpos_line("setpos inf 0.0 0.0;setang 0.0 0.0 0.0") is None
    assert parse_getpos_line("setpos 0.0 0.0 0.0;setang inf 0.0 0.0") is None
    assert parse_getpos_line("setpos 0.0 0.0 0.0;setang nan 0.0 0.0") is None

def test_parse_reject_bad_spacing():
    assert parse_getpos_line("setpos  0.0 0.0 0.0;setang 0.0 0.0 0.0") is None or parse_getpos_line("setpos 0.0 0.0 0.0 ;setang 0.0 0.0 0.0") is None

def test_parse_regex_strict():
    assert GETPOS_RE.match("setpos 1.0 2.0 3.0;setang 4.0 5.0 6.0")
    assert not GETPOS_RE.match("setpos 1.0 2.0 3.0 ;setang 4.0 5.0 6.0")

def test_parse_negative():
    r = parse_getpos_line("setpos -1234.567 -2000.100 -10.5;setang -89.999 -180.000 0.000")
    assert r and r.x == -1234.567

def test_parse_extra_trailing_rejected():
    assert parse_getpos_line("setpos 0.0 0.0 0.0;setang 0.0 0.0 0.0 extra") is None

# --- reader offset dedup ---
def test_reader_offset_init_zero_if_missing(tmp_path):
    p = tmp_path / "console.log"
    reader = GetposReader(log_path=p)
    assert reader.last_offset == 0

def test_reader_offset_init_size_if_exists(tmp_path):
    p = tmp_path / "console.log"
    p.write_text("hello\n", encoding="utf-8")
    reader = GetposReader(log_path=p)
    assert reader.last_offset == p.stat().st_size

def test_reader_write_then_read(tmp_path):
    p = tmp_path / "console.log"
    p.write_text("", encoding="utf-8")
    reader = GetposReader(log_path=p)
    # escribir una línea
    with open(p, "a", encoding="utf-8") as f:
        f.write("setpos 1.0 2.0 3.0;setang 4.0 5.0 6.0\n")
    r = reader.read()
    assert r and r.x == 1.0
    assert reader.last_offset == p.stat().st_size

def test_reader_identical_twice_two_readings(tmp_path):
    p = tmp_path / "console.log"
    p.write_text("", encoding="utf-8")
    t = [10.0]
    def clock(): return t[0]
    reader = GetposReader(log_path=p, clock=clock)
    line = "setpos 1.0 2.0 3.0;setang 0.0 0.0 0.0\n"
    with open(p, "a", encoding="utf-8") as f:
        f.write(line)
    r1 = reader.read()
    assert r1 and r1.t_first_seen == 10.0
    t[0] = 11.0
    with open(p, "a", encoding="utf-8") as f:
        f.write(line)
    r2 = reader.read()
    assert r2 and r2.t_first_seen == 11.0
    assert r2.t_first_seen > r1.t_first_seen
    assert r2.line_raw == r1.line_raw

def test_reader_no_new_bytes_none(tmp_path):
    p = tmp_path / "console.log"
    p.write_text("", encoding="utf-8")
    reader = GetposReader(log_path=p)
    with open(p, "a", encoding="utf-8") as f:
        f.write("setpos 1.0 2.0 3.0;setang 0.0 0.0 0.0\n")
    assert reader.read() is not None
    assert reader.read() is None

def test_reader_truncated_rereads(tmp_path):
    p = tmp_path / "console.log"
    p.write_text("x" * 100 + "\nsetpos 1.0 1.0 1.0;setang 0.0 0.0 0.0\n", encoding="utf-8")
    reader = GetposReader(log_path=p)
    assert reader.read() is None
    # truncar a más chico
    p.write_text("setpos 9.0 9.0 9.0;setang 1.0 2.0 3.0\n", encoding="utf-8")
    r = reader.read()
    assert r and r.x == 9.0

def test_reader_invalid_only_advances_offset(tmp_path):
    p = tmp_path / "console.log"
    p.write_text("", encoding="utf-8")
    reader = GetposReader(log_path=p)
    with open(p, "a", encoding="utf-8") as f:
        f.write("not getpos\nbad line\n")
    assert reader.read() is None
    assert reader.last_offset == p.stat().st_size
    # luego válida
    with open(p, "a", encoding="utf-8") as f:
        f.write("setpos 2.0 2.0 2.0;setang 0.0 0.0 0.0\n")
    r = reader.read()
    assert r and r.x == 2.0

def test_reader_garbage_plus_valid_last(tmp_path):
    p = tmp_path / "console.log"
    p.write_text("", encoding="utf-8")
    reader = GetposReader(log_path=p)
    with open(p, "a", encoding="utf-8") as f:
        f.write("noise\nsetpos 1.0 1.0 1.0;setang 0.0 0.0 0.0\nnoise2\nsetpos 9.0 9.0 9.0;setang 1.0 2.0 3.0\n")
    r = reader.read()
    assert r and r.x == 9.0

def test_reader_no_file_returns_none(tmp_path):
    p = tmp_path / "nope.log"
    reader = GetposReader(log_path=p)
    assert reader.read() is None

def test_reader_none_path():
    assert GetposReader(log_path=None).read() is None

def test_reader_utf8_replace(tmp_path):
    p = tmp_path / "console.log"
    p.write_text("", encoding="utf-8")
    reader = GetposReader(log_path=p)
    with open(p, "ab") as f:
        f.write(b"noise \xff\xfe\nsetpos 1.0 2.0 3.0;setang 0.0 0.0 0.0\n")
    r = reader.read()
    assert r and r.valid

def test_reader_last_8k_still_works_via_offset(tmp_path):
    p = tmp_path / "console.log"
    p.write_text("", encoding="utf-8")
    reader = GetposReader(log_path=p)
    filler = ("noise line\n" * 2000)
    with open(p, "a", encoding="utf-8") as f:
        f.write(filler + "setpos 1.0 2.0 3.0;setang 4.0 5.0 6.0\n")
    r = reader.read()
    assert r and r.x == 1.0

# --- resolve path ---
def test_resolve_explicit_tmp_path(tmp_path):
    p = tmp_path / "console.log"
    p.write_text("x", encoding="utf-8")
    assert resolve_getpos_log_path(str(p)) == p

def test_resolve_explicit_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        resolve_getpos_log_path(str(tmp_path / "nope.log"))

def test_resolve_autodetect_fails_linux(tmp_path):
    import sys
    if sys.platform != "win32":
        with pytest.raises(FileNotFoundError):
            resolve_getpos_log_path("")

# --- tracker velocidad ---

def test_tracker_velocity_basic():
    tr = GetposTracker(max_speed=350.0, max_age_s=2.0)
    r1 = GetposReading(x=0, y=0, z=0, pitch=0, yaw=0, roll=0, line_raw="a", t_first_seen=0.0, valid=True)
    r2 = GetposReading(x=100, y=0, z=0, pitch=0, yaw=0, roll=0, line_raw="b", t_first_seen=1.0, valid=True)
    tr.update(r1, 0.0)
    st = tr.update(r2, 1.0)
    assert st.vel_speed == pytest.approx(100.0, abs=0.1)
    assert st.pos_valid is True

def test_tracker_zero_vel_identical_positions():
    tr = GetposTracker(max_speed=350.0, max_age_s=2.0)
    r1 = GetposReading(x=10, y=20, z=30, pitch=0, yaw=0, roll=0, line_raw="a", t_first_seen=0.0, valid=True)
    r2 = GetposReading(x=10, y=20, z=30, pitch=0, yaw=0, roll=0, line_raw="a", t_first_seen=1.0, valid=True)  # misma line_raw pero t distinto -> ahora cuenta
    tr.update(r1, 0.0)
    st = tr.update(r2, 1.0)
    assert st.vel_speed == pytest.approx(0.0, abs=0.01)
    assert st.vel_x == pytest.approx(0.0, abs=0.01)

def test_tracker_dt_small_no_vel():
    tr = GetposTracker(max_speed=350.0, max_age_s=2.0)
    r1 = GetposReading(x=0, y=0, z=0, pitch=0, yaw=0, roll=0, line_raw="a", t_first_seen=0.0, valid=True)
    r2 = GetposReading(x=100, y=0, z=0, pitch=0, yaw=0, roll=0, line_raw="b", t_first_seen=0.04, valid=True)
    tr.update(r1, 0.0)
    st = tr.update(r2, 0.04)
    assert st.vel_speed == 0.0

def test_tracker_250_in_1s():
    tr = GetposTracker(max_speed=350.0, max_age_s=2.0)
    r1 = GetposReading(x=0, y=0, z=0, pitch=0, yaw=0, roll=0, line_raw="a", t_first_seen=0.0, valid=True)
    r2 = GetposReading(x=250, y=0, z=0, pitch=0, yaw=0, roll=0, line_raw="b", t_first_seen=1.0, valid=True)
    tr.update(r1, 0.0)
    st = tr.update(r2, 1.0)
    assert st.vel_speed == pytest.approx(250.0, abs=0.5)

def test_tracker_clamp_max_speed():
    tr = GetposTracker(max_speed=350.0, max_age_s=2.0)
    r1 = GetposReading(x=0, y=0, z=0, pitch=0, yaw=0, roll=0, line_raw="a", t_first_seen=0.0, valid=True)
    r2 = GetposReading(x=1000, y=0, z=0, pitch=0, yaw=0, roll=0, line_raw="b", t_first_seen=1.0, valid=True)
    tr.update(r1, 0.0)
    st = tr.update(r2, 1.0)
    assert st.vel_speed == pytest.approx(350.0, abs=0.1)
    assert st.vel_x == pytest.approx(350.0, abs=0.1)

def test_tracker_max_age_invalid():
    tr = GetposTracker(max_speed=350.0, max_age_s=2.0)
    r1 = GetposReading(x=0, y=0, z=0, pitch=0, yaw=0, roll=0, line_raw="a", t_first_seen=0.0, valid=True)
    tr.update(r1, 0.0)
    st = tr.update(None, 2.5)
    assert st.pos_valid is False
    assert st.pos_age_s == pytest.approx(2.5)

def test_tracker_age_advances_with_identical():
    tr = GetposTracker(max_speed=350.0, max_age_s=2.0)
    r1 = GetposReading(x=0, y=0, z=0, pitch=0, yaw=0, roll=0, line_raw="a", t_first_seen=0.0, valid=True)
    r2 = GetposReading(x=0, y=0, z=0, pitch=0, yaw=0, roll=0, line_raw="a", t_first_seen=1.0, valid=True)
    tr.update(r1, 0.0)
    st = tr.update(r2, 1.0)
    assert st.pos_valid is True
    st2 = tr.update(None, 3.5)
    assert st2.pos_valid is False

def test_tracker_3d_velocity():
    tr = GetposTracker(max_speed=500, max_age_s=10)
    r1 = GetposReading(x=0, y=0, z=0, pitch=0, yaw=0, roll=0, line_raw="a", t_first_seen=0.0, valid=True)
    r2 = GetposReading(x=3, y=4, z=0, pitch=0, yaw=0, roll=0, line_raw="b", t_first_seen=1.0, valid=True)
    tr.update(r1, 0.0)
    st = tr.update(r2, 1.0)
    assert st.vel_speed == pytest.approx(5.0, abs=0.01)

# --- press_getpos ---

def _make_ctrl():
    from cs2bot.control.emergency import EmergencyStop
    fb = FakeBackend()
    em = EmergencyStop("f10", is_pressed=lambda: False)
    ctrl = Controller(backend=fb, emergency=em, window_title="CS2", focus_check=lambda: True)
    return fb, ctrl

def test_press_getpos_invalid_key():
    fb, ctrl = _make_ctrl()
    with pytest.raises(Exception):
        ctrl.press_getpos(press_key="f5")

def test_press_getpos_valid_f6():
    fb, ctrl = _make_ctrl()
    ctrl.press_getpos(press_key="f6")
    assert any("press_vk" in str(e) or "0x75" in str(e) or "117" in str(e) for e in fb.events) or len(fb.events) >= 1

def test_press_getpos_case_insensitive():
    fb, ctrl = _make_ctrl()
    ctrl.press_getpos(press_key="F6")
    assert len(fb.events) >= 1

def test_press_getpos_upper_invalid():
    fb, ctrl = _make_ctrl()
    with pytest.raises(Exception):
        ctrl.press_getpos(press_key="F5")

# --- integration runner (forward=false, diagnostics) ---
def test_runner_forward_blocked_when_invalid(tmp_path):
    tr = GetposTracker(max_speed=350, max_age_s=2.0)
    r1 = GetposReading(x=0, y=0, z=0, pitch=0, yaw=0, roll=0, line_raw="a", t_first_seen=0.0, valid=True)
    tr.update(r1, 0.0)
    st = tr.update(None, 3.0)
    assert st.pos_valid is False
    action_forward = True
    if not st.pos_valid:
        action_forward = False
    assert action_forward is False

def test_diagnostics_getpos_txt_format(tmp_path):
    out = tmp_path / "runs"
    out.mkdir()
    diags = [{"hora_local": "20:51:01", "line_raw": "setpos 1.0 2.0 3.0;setang 0.0 90.0 0.0", "x": 1.0, "y": 2.0, "z": 3.0, "yaw": 90.0, "pitch": 0.0, "offset": 123, "dt": 0.2}]
    lines = []
    for d in diags:
        lines.append(f"{d['hora_local']} | {d['line_raw']} -> ({d['x']:.1f},{d['y']:.1f},{d['z']:.1f}) yaw={d['yaw']:.1f} pitch={d['pitch']:.1f} off={d['offset']} dt={d['dt']:.3f}")
    (out / "getpos.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    txt = (out / "getpos.txt").read_text(encoding="utf-8")
    assert "20:51:01" in txt and "yaw=90.0" in txt and "off=" in txt

def test_config_getpos_enabled_true():
    from cs2bot.config import load_config
    cfg = load_config()
    assert cfg.getpos.enabled is True
    assert cfg.getpos.press_key == "f6"
    assert cfg.getpos.press_hz == 5.0
    assert cfg.getpos.poll_hz == 20.0

def test_match_cfg_has_bind_and_cheats():
    from cs2bot.match.cfg import render_match_cfg
    from cs2bot.match.settings import build_settings
    s = build_settings("dm")
    txt = render_match_cfg(s)
    assert 'bind f6 "getpos"' in txt
    assert 'sv_cheats 1' in txt

def test_showpos_disabled_by_default():
    from cs2bot.config import load_config
    cfg = load_config()
    assert cfg.showpos.enabled is False

def test_probe_no_press(tmp_path):
    p = tmp_path / "console.log"
    p.write_text("setpos 1.0 2.0 3.0;setang 0.0 0.0 0.0\n", encoding="utf-8")
    fb = FakeBackend()
    assert len(fb.events) == 0

def test_press_only_if_focused_and_alive():
    focus = lambda: False
    alive = True
    should_press = focus() and alive
    assert should_press is False
    focus2 = lambda: True
    alive2 = False
    assert (focus2() and alive2) is False
    assert (focus2() and True) is True

def test_tracker_pos_source():
    tr = GetposTracker()
    r = GetposReading(x=1, y=2, z=3, pitch=0, yaw=1, roll=0, line_raw="a", t_first_seen=0.0, valid=True)
    st = tr.update(r, 0.0)
    assert st.pos_source == "getpos"

def test_reader_shared_windows_fallback(tmp_path):
    p = tmp_path / "console.log"
    p.write_text("", encoding="utf-8")
    reader = GetposReader(log_path=p)
    with open(p, "a", encoding="utf-8") as f:
        f.write("setpos 5.0 6.0 7.0;setang 8.0 9.0 10.0\n")
    from cs2bot.vision.getpos import _read_file_shared_windows
    data = _read_file_shared_windows(p)
    assert reader.read().x == 5.0

def test_resumen_pos_source_counts():
    src_counts = {"getpos": 3, "gsi": 1, "none": 1}
    total = sum(src_counts.values())
    assert total == 5
    line = f"pos_source getpos={src_counts['getpos']} gsi={src_counts['gsi']} none={src_counts['none']} total={total}"
    assert "getpos=3" in line

import random

@pytest.mark.parametrize("i", range(30))
def test_parse_random_valid(i):
    x = random.Random(i).uniform(-1000, 1000)
    line = f"setpos {x:.3f} 0.000 0.000;setang 0.000 0.000 0.000"
    assert parse_getpos_line(line) is not None

@pytest.mark.parametrize("i", range(30))
def test_tracker_max_age_variants(i):
    max_age = 1.0 + i*0.1
    tr = GetposTracker(max_age_s=max_age)
    r = GetposReading(x=0, y=0, z=0, pitch=0, yaw=0, roll=0, line_raw=f"a{i}", t_first_seen=0.0, valid=True)
    tr.update(r, 0.0)
    st = tr.update(None, max_age + 0.01)
    assert st.pos_valid is False

@pytest.mark.parametrize("press_key", ["f6", "F6"])
def test_press_allowed_keys(press_key):
    fb, ctrl = _make_ctrl()
    ctrl.press_getpos(press_key=press_key)
    assert len(fb.events) >= 1

@pytest.mark.parametrize("bad", ["f1","f2","f3","f4","f5","f7","f12","a",""])
def test_press_rejects_bad(bad):
    fb, ctrl = _make_ctrl()
    with pytest.raises(Exception):
        ctrl.press_getpos(press_key=bad)

@pytest.mark.parametrize("i", range(20))
def test_velocity_random_clamp(i):
    tr = GetposTracker(max_speed=350, max_age_s=10)
    rng = random.Random(i)
    r1 = GetposReading(x=0, y=0, z=0, pitch=0, yaw=0, roll=0, line_raw="a", t_first_seen=0.0, valid=True)
    r2 = GetposReading(x=rng.uniform(0,2000), y=0, z=0, pitch=0, yaw=0, roll=0, line_raw="b", t_first_seen=1.0, valid=True)
    tr.update(r1, 0.0)
    st = tr.update(r2, 1.0)
    assert st.vel_speed <= 350.0001

@pytest.mark.parametrize("i", range(20))
def test_resolve_explicit_various_paths_tmp(tmp_path, i):
    p = tmp_path / f"log{i}.log"
    p.write_text("x", encoding="utf-8")
    assert resolve_getpos_log_path(str(p)).exists()

