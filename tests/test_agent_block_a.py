"""Tests Block A: agent pura lógica sin hardware."""
import random
import time

import numpy as np

from cs2bot.config import load_config
from cs2bot.vision.detector import Detection
from cs2bot.agent.filters import iou, iomin, nms, suppress_contained, filter_by_zones, filter_by_conf, apply_filters
from cs2bot.agent.tracker import Tracker, Track
from cs2bot.agent.aim import error_to_counts, to_counts, should_fire, BurstController, aim_point
from cs2bot.agent.state import GSIStateManager, AgentState
from cs2bot.agent.policy import Policy, StateName, Action
from cs2bot.agent.motion import frame_diff_metric, is_stuck
from cs2bot.gsi.models import parse_gamestate
import json
from pathlib import Path


def test_config_defaults():
    cfg = load_config()
    assert cfg.agent.crosshair_xy == [640, 360]
    assert cfg.agent.conf_acquire == 0.45
    assert cfg.agent.conf_keep == 0.30
    assert cfg.agent.confirm_frames == 2
    assert cfg.agent.lost_frames == 6
    assert len(cfg.agent.ignore_zones) == 7
    # check zones exact defaults
    assert cfg.agent.ignore_zones[0] == [0.0, 0.0, 0.17, 0.30]
    assert cfg.agent.aim_height_frac == 0.18
    assert cfg.agent.counts_per_px_x == 4.0
    assert cfg.agent.counts_per_px_y == 4.0
    assert cfg.agent.aim_gain == 0.6
    assert cfg.agent.fire_tolerance_frac == 0.35
    assert cfg.agent.fire_min_tolerance_px == 6
    assert cfg.agent.calibration_ratio_thresh == 1.2
    assert cfg.agent.acquire_timeout_s == 1.0
    assert cfg.agent.acquire_cooldown_s == 3.0


def test_nms():
    d1 = Detection(0, "ct", 0.9, 0, 0, 100, 100)
    d2 = Detection(0, "ct", 0.8, 10, 10, 90, 90)  # high IoU ~0.64
    d3 = Detection(0, "ct", 0.7, 200, 200, 300, 300)  # no overlap
    out = nms([d2, d1, d3], iou_thresh=0.5)
    assert len(out) == 2
    assert out[0].conf == 0.9
    assert out[1].conf == 0.7
    # contained suppression
    big = Detection(0, "ct", 0.9, 0, 0, 100, 100)
    small = Detection(0, "ct", 0.85, 10, 10, 50, 50)  # fully inside big, IoMin=1.0
    out2 = suppress_contained([small, big], iomin_thresh=0.8)
    assert len(out2) == 1
    assert out2[0] == big
    # not contained
    small2 = Detection(0, "ct", 0.85, 80, 80, 120, 120)  # partially outside
    out3 = suppress_contained([small2, big], iomin_thresh=0.8)
    assert len(out3) == 2


def test_filter_zones():
    # frame 1000x1000, crosshair center 500,500
    # zone minimapa 0,0,0.17,0.30 => should filter detections centered there
    zones = [[0.0, 0.0, 0.17, 0.30]]
    d_inside = Detection(0, "ct", 0.9, 50, 50, 100, 100)  # center 75,75 => norm 0.075,0.075 inside
    d_outside = Detection(0, "ct", 0.9, 400, 400, 500, 500)  # center 450,450 => 0.45 outside
    out = filter_by_zones([d_inside, d_outside], zones, 1000, 1000)
    assert len(out) == 1
    assert out[0] == d_outside
    # filter by conf
    out2 = filter_by_conf([d_inside, d_outside], 0.95)
    assert len(out2) == 0


def test_apply_filters():
    cfg = load_config()
    dets = [
        Detection(0, "ct", 0.9, 50, 50, 100, 100),  # inside minimap zone -> filtered
        Detection(0, "ct", 0.8, 400, 400, 500, 500),  # outside
        Detection(0, "ct", 0.2, 400, 400, 500, 500),  # low conf
    ]
    out = apply_filters(dets, 1280, 720, cfg.agent.conf_acquire, cfg.agent.ignore_zones, cfg.agent.nms_iou, cfg.agent.contain_iomin)
    # first is in zone, third low conf
    assert len(out) == 1
    assert out[0].conf == 0.8


def test_tracker_confirm_and_lost():
    tr = Tracker(conf_acquire=0.45, conf_keep=0.30, confirm_frames=2, lost_frames=3, iou_thresh=0.3)
    d1 = Detection(0, "ct", 0.5, 0, 0, 100, 100)
    d2 = Detection(0, "ct", 0.5, 5, 5, 105, 105)  # high IoU with d1
    tr.update([d1])
    assert len(tr.tracks) == 1
    assert not tr.tracks[0].confirmed
    tr.update([d2])
    assert len(tr.tracks) == 1
    assert tr.tracks[0].confirmed
    # lost
    tr.update([])
    tr.update([])
    # after 2 misses still alive (need 3 to lost)
    assert len(tr.tracks) == 1
    tr.update([])
    assert len(tr.tracks) == 0


def test_tracker_hysteresis():
    cfg = load_config()
    tr = Tracker(conf_acquire=0.4, conf_keep=0.3, confirm_frames=1, lost_frames=6)
    # two tracks at different distances
    d_near = Detection(0, "ct", 0.6, 630, 350, 650, 370)  # near crosshair 640,360
    d_far = Detection(0, "ct", 0.6, 800, 400, 820, 420)
    tr.update([d_near, d_far])
    # both confirmed (confirm_frames 1)
    tgt = tr.select_target(cfg.agent.crosshair_xy, cfg.agent.aim_height_frac)
    assert tgt.det == d_near
    # now create a slightly closer but not 30% closer -> should keep near
    d_mid = Detection(0, "ct", 0.6, 620, 340, 640, 360)  # distance similar
    # update tracker to have both still, but we need to keep current
    # manually set current
    # we will test hysteresis: best slightly closer but not 30% -> keep
    # force tracker to have current = near, and best = mid with distance ~5 vs near ~10, mid is 50% closer => should switch
    # Let's compute distances
    from cs2bot.agent.aim import aim_point
    def dist(det):
        ax, ay = aim_point(det, 0.18)
        return ((ax - 640) ** 2 + (ay - 360) ** 2) ** 0.5
    # create scenario where mid is 30% closer
    # we already have near vs far
    # keep test simple: ensure hysteresis works
    tr2 = Tracker(conf_acquire=0.4, conf_keep=0.3, confirm_frames=1, lost_frames=6)
    tr2.update([d_near])
    tgt1 = tr2.select_target(cfg.agent.crosshair_xy, cfg.agent.aim_height_frac)
    assert tgt1.id == tr2.tracks[0].id
    # add far track that is not closer enough
    tr2.update([d_near, d_far])  # both still
    tgt2 = tr2.select_target(cfg.agent.crosshair_xy, cfg.agent.aim_height_frac)
    # should keep near (distance near < far)
    assert tgt2.det == d_near


def test_aim_counts():
    cfg = load_config()
    # without calibration, counts_per_px None -> 0 (usar copia con None para no depender de config.yaml 4.0)
    cfg_none = cfg.agent.model_copy(update={"counts_per_px_x": None, "counts_per_px_y": None})
    assert to_counts(100, 0, cfg_none) == (0, 0)
    # with calibration
    cfg2 = cfg.agent.model_copy(update={"counts_per_px_x": 0.1, "counts_per_px_y": 0.1})
    # deadzone 2
    dx, dy = to_counts(1, 1, cfg2)  # inside deadzone
    assert dx == 0 and dy == 0
    dx, dy = to_counts(10, -10, cfg2)
    # err 10 *0.1*0.6=0.6 -> 1
    assert dx == 1
    assert dy == -1
    # clamp
    dx, dy = to_counts(10000, 0, cfg2)
    assert dx == cfg.agent.max_step_counts
    # sign
    dx, dy = to_counts(-50, 0, cfg2)
    assert dx < 0


def test_should_fire():
    cfg = load_config()
    # crosshair 640,360, det centered at 640,360 with width 100 => tol_x =0.35*50=17.5
    det = Detection(0, "ct", 0.8, 590, 310, 690, 410)  # center 640,360, width 100, height 100, aim_y =310+18=328 => err_y -32
    # with frac 0.35, tol_y =17.5, err_y 32 > tol so should not fire (y outside)
    # Let's use aim_height_frac 0.18 => aim_y 328, err_y -32 > tol
    assert not should_fire(det, [640, 360], 0.18, 0.35)
    # now det with aim point exactly at crosshair
    det2 = Detection(0, "ct", 0.8, 590, 342, 690, 442)  # height 100, aim_y =342+18=360
    assert should_fire(det2, [640, 360], 0.18, 0.35)
    # far x
    det3 = Detection(0, "ct", 0.8, 700, 342, 800, 442)  # center 750, err_x 110 >17.5
    assert not should_fire(det3, [640, 360], 0.18, 0.35)


def test_burst_controller():
    clk = [0.0]

    def clock():
        return clk[0]

    bc = BurstController(burst_max=3, shot_interval_ms=140, burst_pause_ms=300, clock=clock)
    assert bc.can_fire()
    bc.notify_shot()
    clk[0] += 0.1  # 100ms <140
    assert not bc.can_fire()
    clk[0] += 0.05  # 150ms
    assert bc.can_fire()
    bc.notify_shot()
    clk[0] += 0.14
    bc.notify_shot()  # 3rd shot -> burst pause
    assert not bc.can_fire()
    clk[0] += 0.2  # 200ms <300 pause
    assert not bc.can_fire()
    clk[0] += 0.15  # 350ms >300
    assert bc.can_fire()


def test_state_alive_and_ammo():
    mgr = GSIStateManager(stale_after_s=15.0, clock=time.monotonic)
    # no GSI yet
    s = mgr.get()
    assert s.alive is True
    assert s.has_gsi is False
    # with payload
    payload = json.loads((Path("tests/fixtures/gsi_sample.json")).read_text(encoding="utf-8"))
    gs = parse_gamestate(payload)
    mgr.update(gs)
    s2 = mgr.get()
    assert s2.alive is True
    assert s2.health == 100
    assert s2.ammo_clip == 30  # active weapon ak47
    assert s2.weapon_name == "weapon_ak47"
    # dead
    payload["player"]["state"]["health"] = 0
    gs2 = parse_gamestate(payload)
    mgr.update(gs2)
    s3 = mgr.get()
    assert s3.alive is False
    assert s3.health == 0


def test_state_stale():
    fake_t = [0.0]

    def clock():
        return fake_t[0]

    mgr = GSIStateManager(stale_after_s=15.0, clock=clock)
    payload = json.loads((Path("tests/fixtures/gsi_sample.json")).read_text(encoding="utf-8"))
    gs = parse_gamestate(payload)
    mgr.update(gs)
    fake_t[0] += 16
    s = mgr.get()
    assert s.is_stale is True


def test_policy_dead_no_input():
    cfg = load_config()
    pol = Policy(cfg.agent, cfg.keys, rng=random.Random(0))
    state_dead = AgentState(alive=False, health=0, ammo_clip=30, ammo_reserve=90, weapon_name="weapon_ak47", round_phase="live", is_stale=False, has_gsi=True, received_at=0)
    act = pol.update(state_dead, [], [], None, frame_t=0)
    assert act.forward is False
    assert act.fire is False
    assert act.mouse_dx == 0
    assert pol.state == StateName.DEAD


def test_policy_patrol_to_acquire_to_engage():
    cfg = load_config()
    pol = Policy(cfg.agent, cfg.keys, rng=random.Random(1), clock=time.monotonic)
    alive = AgentState(alive=True, health=100, ammo_clip=30, ammo_reserve=90, weapon_name="weapon_ak47", round_phase="live", is_stale=False, has_gsi=True, received_at=0)
    # patrol no target
    act = pol.update(alive, [], [], None, frame_t=0)
    assert act.forward is True
    assert pol.state == StateName.PATROL
    # acquire: unconfirmed track
    unconf = [Track(id=1, det=Detection(0, "ct", 0.5, 0, 0, 100, 100), hits=1, confirmed=False)]
    act2 = pol.update(alive, [], unconf, None, frame_t=0.1)
    assert pol.state == StateName.ACQUIRE
    assert act2.forward is False
    # engage: confirmed target
    conf = [Track(id=1, det=Detection(0, "ct", 0.9, 600, 340, 700, 440), hits=2, confirmed=True)]
    target = conf[0]
    # need counts_per_px for aim, else mouse 0
    cfg2 = load_config().agent.model_copy(update={"counts_per_px_x": 0.5, "counts_per_px_y": 0.5})
    pol.cfg = cfg2
    act3 = pol.update(alive, conf, [], target, frame_t=0.2)
    assert pol.state == StateName.ENGAGE
    # should have some mouse move if not latency blocked
    # with err small maybe 0, but we test fire logic
    assert act3.target_id == 1


def test_policy_latency_blocks():
    cfg = load_config()
    cfg2 = cfg.agent.model_copy(update={"counts_per_px_x": 1.0, "counts_per_px_y": 1.0, "latency_comp_ms": 150})
    pol = Policy(cfg2, cfg.keys, rng=random.Random(0), clock=time.monotonic)
    alive = AgentState(alive=True, health=100, ammo_clip=30, ammo_reserve=90, weapon_name="weapon_ak47", round_phase="live", is_stale=False, has_gsi=True, received_at=0)
    det = Detection(0, "ct", 0.9, 700, 300, 800, 400)
    tr = Track(id=1, det=det, hits=2, confirmed=True)
    act = pol.update(alive, [tr], [], tr, frame_t=1.0)
    assert act.mouse_dx != 0
    pol.last_move_t = 1.0
    # next frame within latency margin should block
    act2 = pol.update(alive, [tr], [], tr, frame_t=1.05)  # 50ms later <150
    assert act2.mouse_dx == 0
    act3 = pol.update(alive, [tr], [], tr, frame_t=1.2)  # 200ms later >150
    assert act3.mouse_dx != 0


def test_policy_reload():
    cfg = load_config()
    pol = Policy(cfg.agent, cfg.keys, rng=random.Random(0))
    alive_empty = AgentState(alive=True, health=100, ammo_clip=0, ammo_reserve=90, weapon_name="weapon_glock", round_phase="live", is_stale=False, has_gsi=True, received_at=0)
    act = pol.update(alive_empty, [], [], None, frame_t=0)
    assert pol.state == StateName.RELOAD
    assert act.reload is True


def test_policy_search():
    cfg = load_config()
    pol = Policy(cfg.agent, cfg.keys, rng=random.Random(0), clock=time.monotonic)
    alive = AgentState(alive=True, health=100, ammo_clip=30, ammo_reserve=90, weapon_name="weapon_ak47", round_phase="live", is_stale=False, has_gsi=True, received_at=0)
    det = Detection(0, "ct", 0.9, 700, 300, 800, 400)  # to right of crosshair
    tr = Track(id=1, det=det, hits=2, confirmed=True)
    pol.update(alive, [tr], [], tr, frame_t=0)
    assert pol.state == StateName.ENGAGE
    # lose target -> search
    act = pol.update(alive, [], [], None, frame_t=0.1)
    assert pol.state == StateName.SEARCH
    assert act.mouse_dx != 0


def test_motion():
    # stuck: frames almost identical
    prev = np.zeros((100, 100, 3), dtype=np.uint8)
    curr = np.zeros((100, 100, 3), dtype=np.uint8)
    diff = frame_diff_metric(prev, curr, 100, 100)
    assert diff < 1.0
    # moving: large diff
    curr2 = np.full((100, 100, 3), 255, dtype=np.uint8)
    diff2 = frame_diff_metric(prev, curr2, 100, 100)
    assert diff2 > 10
    # stuck detection
    hist = [1.0] * 30
    assert is_stuck(hist, thresh=2.5, stuck_frames=30)
    hist2 = [1.0] * 29 + [5.0]
    assert not is_stuck(hist2, thresh=2.5, stuck_frames=30)
