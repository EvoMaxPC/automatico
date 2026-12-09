"""Tests punto 1-3: acquire_timeout, fire_min_tolerance, log/resumen."""

import random
import time
import json

import numpy as np

from cs2bot.config import load_config
from cs2bot.agent.policy import Policy, StateName
from cs2bot.agent.aim import should_fire
from cs2bot.vision.detector import Detection
from cs2bot.agent.state import AgentState


def test_acquire_timeout_and_cooldown():
    cfg = load_config()
    # cfg default acquire_timeout 1.0, cooldown 3.0
    assert cfg.agent.acquire_timeout_s == 1.0
    assert cfg.agent.acquire_cooldown_s == 3.0

    # policy con clock controlado
    t = [0.0]
    def clock():
        return t[0]
    rng = random.Random(0)
    from cs2bot.agent.tracker import Track
    policy = Policy(cfg.agent, cfg.keys, rng=rng, clock=clock)
    # estado inicial PATROL
    assert policy.state == StateName.PATROL

    # simular unconfirmed track constante
    det = Detection(cls=0, name="ct", conf=0.5, x1=600, y1=340, x2=700, y2=440)
    track = Track(id=1, det=det, hits=1, misses=0, confirmed=False)

    alive_state = AgentState(alive=True, health=100, ammo_clip=30, ammo_reserve=90, weapon_name="weapon_ak47", round_phase=None, is_stale=False, has_gsi=True, received_at=0)

    # primer update -> ACQUIRE
    t[0] = 0.0
    act = policy.update(alive_state, [], [track], None, frame_t=0.0)
    assert act.state == "ACQUIRE"
    assert policy.acquire_timeouts == 0

    # avanzar 0.5s sigue en ACQUIRE
    t[0] = 0.5
    act = policy.update(alive_state, [], [track], None, frame_t=0.5)
    assert act.state == "ACQUIRE"

    # avanzar a 1.1s > timeout 1.0 -> debe volver a PATROL y contar timeout, e ignorar pista
    t[0] = 1.1
    act = policy.update(alive_state, [], [track], None, frame_t=1.1)
    assert act.state == "PATROL"
    assert policy.acquire_timeouts == 1
    assert 1 in policy.ignored_unconfirmed

    # durante cooldown (1.1 a 4.1) no debe reentrar en ACQUIRE aunque siga habiendo pista
    t[0] = 2.0
    act = policy.update(alive_state, [], [track], None, frame_t=2.0)
    assert act.state == "PATROL"  # sigue PATROL, ignorada

    # después de cooldown (4.2) debe poder volver a ACQUIRE
    t[0] = 4.5
    act = policy.update(alive_state, [], [track], None, frame_t=4.5)
    assert act.state == "ACQUIRE"


def test_acquire_timeout_counts_and_cooldown_validation():
    # validar config que rechace valores inválidos
    from cs2bot.config import AgentConfig
    import pytest
    # timeout debe ser >=0.1
    with pytest.raises(Exception):
        AgentConfig(acquire_timeout_s=0.05)
    with pytest.raises(Exception):
        AgentConfig(acquire_cooldown_s=-1)
    # válido
    cfg = AgentConfig(acquire_timeout_s=2.5, acquire_cooldown_s=4.0)
    assert cfg.acquire_timeout_s == 2.5


def test_fire_min_tolerance():
    cfg = load_config()
    assert cfg.agent.fire_min_tolerance_px == 6
    # caja pequeña 20x20, frac 0.35 => tol frac = 0.35*10=3.5 <6 => efectiva 6
    # error 5px dentro de 6 debe disparar, antes no
    det_small = Detection(cls=0, name="ct", conf=0.9, x1=630, y1=350, x2=650, y2=370)  # w=20 h=20
    # aim point = (640, 353.6) con aim_height 0.18 => y = 350+0.18*20=353.6
    # crosshair 640,360 => err_x 0, err_y -6.4
    # con tol_x 6, tol_y 6 => err_y -6.4 >6? abs 6.4 >6 => no dispara, pero si min 6, tol_y =6 => no dispara aún
    # probemos error x 5.5
    det = Detection(cls=0, name="ct", conf=0.9, x1=600, y1=340, x2=620, y2=360)  # w20 h20
    # aim center x 610, y 343.6
    # crosshair 640,360 => err -30, -16.4 => fuera
    # Necesitamos caso donde err=5 y tol frac da 3.5, min 6 cambia resultado
    # Usaremos det 40x40 => frac tol 7 >6, no cambia; det 10x10 => 1.75 <6
    det_tiny = Detection(cls=0, name="ct", conf=0.9, x1=635, y1=355, x2=645, y2=365)  # w10 h10 aim x640 y356.8
    # crosshair 640,360 err 0,-3.2 tol frac 1.75 => old no fire (3.2>1.75) pero new fire (3.2<6)
    # old impl con frac 0.35 daría tol 1.75, no fuego; new con min 6 da fuego
    old_fire = should_fire(det_tiny, [640,360], 0.18, 0.35, fire_min_tolerance_px=0)
    new_fire = should_fire(det_tiny, [640,360], 0.18, 0.35, fire_min_tolerance_px=6)
    assert old_fire is False
    assert new_fire is True

    # Caja grande debe usar frac
    det_big = Detection(cls=0, name="ct", conf=0.9, x1=500, y1=200, x2=700, y2=400)  # w200 h200 aim 600,236
    # err x -40, y -124 tol frac 35,35 -> fuego si err dentro? -40 >35 no fuego igual
    # Pero con min 6 no cambia
    assert should_fire(det_big, [600,236], 0.18, 0.35) is True


def test_runner_log_contains_conf_and_size(tmp_path):
    from cs2bot.agent.runner import run_agent_loop
    from cs2bot.agent.filters import apply_filters
    cfg = load_config()
    # fake capture
    class FakeCap:
        def grab(self):
            return np.zeros((720,1280,3), dtype=np.uint8)
        def close(self): pass
    fake_cap = FakeCap()
    det = Detection(cls=0, name="ct", conf=0.88, x1=600, y1=340, x2=700, y2=440)
    class FakeDet:
        def predict(self, frame):
            return [det]
    fake_det = FakeDet()
    class FakeCtrl:
        def key_down(self, n): pass
        def key_up(self, n): pass
        def mouse_move(self, dx, dy): pass
        def click(self, *a, **k): pass
        def tap(self, *a, **k): pass
        def release_all(self): pass
        @property
        def _emergency(self):
            class E: 
                def stop(self): pass
            return E()
    fake_ctrl = FakeCtrl()
    class FakeGSI:
        def latest(self):
            from cs2bot.gsi.models import GameState, Player, PlayerState, Weapon
            w = Weapon(name="weapon_ak47", type="Rifle", ammo_clip=30, ammo_reserve=90, state="active")
            ps = PlayerState(health=100, armor=0)
            pl = Player(steamid="1", name="t", team="CT", state=ps, weapons={"0": w}, match_stats={})
            return GameState(player=pl, map=None, round=None, provider=None, auth=None)
    fake_gsi = FakeGSI()
    clock_t = [0.0]
    def clock():
        clock_t[0] += 0.05
        return clock_t[0]
    out_dir = tmp_path / "run_log_test"
    result = run_agent_loop(
        cfg=cfg, capture=fake_cap, detector=fake_det, controller=fake_ctrl, gsi_server=fake_gsi,
        output_dir=out_dir, seconds=0.3, dry_run=True, emergency=type("E", (), {"triggered": False})(),
        clock=clock, focus_check=lambda: True
    )
    # verificar log.jsonl tiene nuevos campos
    log_path = out_dir / "log.jsonl"
    assert log_path.exists()
    lines = log_path.read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) > 0
    entry = json.loads(lines[0])
    assert "target_conf" in entry
    assert "target_w" in entry
    assert "target_h" in entry
    assert "best_det_conf" in entry
    assert "best_det_w" in entry
    assert "best_det_h" in entry
    # debe tener al menos best_det_conf 0.88 en algún frame
    has_best = any(json.loads(l).get("best_det_conf") == 0.88 for l in lines)
    assert has_best

    # resumen debe tener episodios y acquire_timeouts
    txt = (out_dir / "resumen.txt").read_text(encoding="utf-8")
    assert "episodios" in txt.lower()
    assert "media" in txt.lower()
    assert "Acquire timeouts" in txt


def test_runner_resumen_episodios(tmp_path):
    from cs2bot.agent.runner import run_agent_loop
    cfg = load_config()
    # secuencia que genera varios episodios de estados diferentes: PATROL -> ACQUIRE -> ENGAGE -> PATROL
    from cs2bot.vision.detector import Detection
    # creamos fake capture y detector que devuelve secuencia
    frames = [np.zeros((720,1280,3), dtype=np.uint8) for _ in range(100)]
    class FakeCap:
        def __init__(self, fr): self.fr=fr; self.i=0
        def grab(self): f=self.fr[self.i%len(self.fr)]; self.i+=1; return f
        def close(self): pass
    # usar reloj que avanza 0.02 por frame
    t = [0.0]
    def clock():
        t[0] += 0.02
        return t[0]
    # detector que alterna: 0.5s PATROL (0 dets), luego 1.5s con unconfirmed, luego confirmado, etc.
    # Simplificamos usando run_agent_loop con tracker que generará episodios reales
    seq = [
        [], [],  # PATROL
        [Detection(0,"ct",0.5,600,340,700,440)], # ACQUIRE (unconfirmed)
        [Detection(0,"ct",0.5,600,340,700,440)], # sigue ACQUIRE (si timeout 1.0 no debe timeout aún)
        [Detection(0,"ct",0.9,600,340,700,440)], # confirmado -> ENGAGE
        [Detection(0,"ct",0.9,600,340,700,440)],
        [], [], [],  # SEARCH/PATROL
    ] * 2
    class FakeDet:
        def __init__(self, seq): self.seq=seq; self.i=0
        def predict(self, frame):
            if self.i < len(self.seq):
                r=self.seq[self.i]
            else:
                r=[]
            self.i+=1
            return r
    fake_gsi = type("G", (), {"latest": lambda self: type("GS", (), {"player": type("P", (), {"state": type("S", (), {"health":100})(), "weapons": {"0": type("W", (), {"ammo_clip":30})()}}), "map":None, "round":None})()})()
    # helper local en vez de `from tests...` que falla en Windows con layout distinto
    # (antes: from tests.test_agent_block_c import FakeGSI)
    class _LocalFakeGSI:
        def __init__(self, health=100, ammo_clip=30):
            self.health = health
            self.ammo_clip = ammo_clip
        def latest(self):
            from cs2bot.gsi.models import GameState, Player, PlayerState, Weapon
            w = Weapon(name="weapon_glock", type="Pistol", ammo_clip=self.ammo_clip, ammo_reserve=90, state="active")
            ps = PlayerState(health=self.health, armor=50)
            pl = Player(steamid="1", name="test", team="CT", state=ps, weapons={"weapon_0": w}, match_stats={})
            return GameState(player=pl, map=None, round=None, provider=None, auth=None)
    fake_gsi = _LocalFakeGSI()
    class FakeCtrl:
        def key_down(self, n): pass
        def key_up(self, n): pass
        def mouse_move(self, dx, dy): pass
        def click(self, *a, **k): pass
        def tap(self, *a, **k): pass
        def release_all(self): pass
        @property
        def _emergency(self):
            class E: 
                def stop(self): pass
            return E()
    out_dir = tmp_path / "ep_test"
    result = run_agent_loop(
        cfg=cfg, capture=FakeCap(frames), detector=FakeDet(seq), controller=FakeCtrl(), gsi_server=fake_gsi,
        output_dir=out_dir, seconds=0.6, dry_run=True, emergency=type("E", (), {"triggered": False})(), clock=clock, focus_check=lambda: True
    )
    txt = (out_dir / "resumen.txt").read_text(encoding="utf-8")
    # debe contener por estado episodios y media/max
    assert "PATROL" in txt
    assert "episodios" in txt
    # acquire timeouts debe aparecer aunque sea 0
    assert "Acquire" in txt
    # result debe tener acquire_timeouts
    assert "acquire_timeouts" in result
    assert "state_episodes" in result


def test_config_counts_and_ratio():
    cfg = load_config()
    assert cfg.agent.counts_per_px_x == 4.0
    assert cfg.agent.counts_per_px_y == 4.0
    assert cfg.agent.calibration_ratio_thresh == 1.2
    # comentarios en yaml
    txt = pathlib.Path("config/config.yaml").read_text(encoding="utf-8")
    assert "4.0" in txt
    assert "3.7-4.5" in txt or "3,7" in txt or "agent-calibrate" in txt

import pathlib
