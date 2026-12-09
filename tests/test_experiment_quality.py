"""Tests calidad de datos experimento: columnas atasco, deltas robustos, n."""
import csv
import json
import time
from pathlib import Path

import numpy as np

from cs2bot.config import load_config
from cs2bot.experiment.metrics import EPISODE_CSV_COLUMNS, extract_gsi_stats, delta_stats, get_recent_snapshot, summarize_metrics

class FakeCapture:
    def __init__(self, frames=None):
        self.frames = frames or [np.zeros((720,1280,3), dtype=np.uint8) for _ in range(100)]
        self.idx=0
    def grab(self):
        f=self.frames[self.idx%len(self.frames)]; self.idx+=1; return f
    def close(self): pass

class FakeDetector:
    def __init__(self, dets=None):
        self.dets=dets or []
    def predict(self, frame): return self.dets

class FakeController:
    def key_down(self,n): pass
    def key_up(self,n): pass
    def tap(self,*a,**k): pass
    def mouse_move(self,dx,dy): pass
    def click(self,*a,**k): pass
    def release_all(self): pass
    @property
    def _emergency(self):
        class E:
            def stop(self): pass
        return E()

class FakeGSIWithStats:
    def __init__(self, kills=0, deaths=0, assists=0, damage=0, rnd=1, age_ok=True):
        self.kills=kills; self.deaths=deaths; self.assists=assists; self.damage=damage; self.rnd=rnd; self.age_ok=age_ok
    def set(self,k,d,a, dmg=0, rnd=1):
        self.kills=k; self.deaths=d; self.assists=a; self.damage=dmg; self.rnd=rnd
    def latest(self):
        from cs2bot.gsi.models import GameState, Player, PlayerState, Weapon, MapInfo
        w=Weapon(name="weapon_ak47", type="Rifle", ammo_clip=30, ammo_reserve=90, state="active")
        ps=PlayerState(health=100)
        try:
            ps.round_totaldmg=self.damage
        except Exception:
            pass
        pl=Player(steamid="1", name="t", team="CT", state=ps, weapons={"0": w}, match_stats={"kills": self.kills, "deaths": self.deaths, "assists": self.assists})
        mp=MapInfo(name="de_dust2", round=self.rnd)
        gs=GameState(player=pl, map=mp)
        if not self.age_ok:
            # hacer viejo >3s
            gs.received_at = time.time() - 10
        else:
            gs.received_at = time.time()
        return gs

class FakeGSIOld:
    def latest(self):
        from cs2bot.gsi.models import GameState, Player, PlayerState, Weapon, MapInfo
        w=Weapon(name="weapon_ak47", type="Rifle", ammo_clip=30, ammo_reserve=90, state="active")
        ps=PlayerState(health=100)
        pl=Player(steamid="1", name="t", team="CT", state=ps, weapons={"0": w}, match_stats={"kills": 5, "deaths": 1, "assists": 0})
        gs=GameState(player=pl, map=MapInfo(name="de_dust2", round=1))
        gs.received_at = time.time() - 10  # viejo
        return gs

class FakeEmergency:
    def __init__(self, triggered=False): self.triggered=triggered
    def start(self): pass
    def stop(self): pass
    def wait(self, timeout=None):
        if self.triggered: return True
        time.sleep(0.001); return False

class _FakeCaptureThread:
    def __init__(self, capture, clock=None):
        self.capture=capture; self.clock=clock or time.monotonic; self._fid=0
    def start(self): pass
    def stop(self): pass
    def get_latest(self):
        f=self.capture.grab(); t=self.clock(); self._fid+=1; return f,t,self._fid

def test_columnas_nuevas_atasco_presentes(tmp_path):
    from cs2bot.experiment.runner import run_experiment
    import cs2bot.agent.runner as runner_mod
    orig=runner_mod.CaptureThread
    runner_mod.CaptureThread=_FakeCaptureThread
    try:
        cfg=load_config()
        cap=FakeCapture()
        det=FakeDetector()
        ctrl=FakeController()
        gsi=FakeGSIWithStats(kills=0)
        t=[0.0]
        def clock(): v=t[0]; t[0]+=0.05; return v
        out_base=tmp_path / "runs"
        out_base.mkdir(parents=True)
        summary=run_experiment(cfg=cfg, capture=cap, detector=det, controller=ctrl, gsi_server=gsi, output_base=out_base, name="coltest", episodes=1, episode_seconds=0.5, pause_seconds=0, clock=clock, emergency=FakeEmergency())
        exp_dir=list(out_base.glob("coltest_*"))[0]
        cols=list(csv.DictReader(open(exp_dir/"episodes.csv", newline="", encoding="utf-8")))[0].keys()
        for c in ["stuck_total","stuck_by_time","stuck_by_motion","stuck_maneuver_s","stats_reset"]:
            assert c in cols, f"falta columna {c}"
        assert "stuck" not in cols
        assert "stuck_time" not in cols
        # summary n
        data=json.loads((exp_dir/"summary.json").read_text(encoding="utf-8"))
        for k,v in data["stats"].items():
            assert "n" in v
            assert "mean" in v
        # report
        assert "stuck_total" in (exp_dir/"report.md").read_text(encoding="utf-8") or "stuck" in (exp_dir/"report.md").read_text(encoding="utf-8")
        # resumen.txt
        txt=(exp_dir/"episode_01"/"resumen.txt").read_text(encoding="utf-8")
        assert "stuck_total:" in txt
        assert "stuck_by_time:" in txt
        assert "stuck_by_motion:" in txt
        assert "stuck_maneuver_s:" in txt
    finally:
        runner_mod.CaptureThread=orig

def test_reinicio_stats_null_y_reset(tmp_path):
    # final < inicial => null y stats_reset true
    start={"kills": 5, "deaths": 1, "assists": 0, "damage": 10, "round": 1}
    end={"kills": 2, "deaths": 0, "assists": 0, "damage": 5, "round": 1}
    delta, reset = delta_stats(start, end)
    assert delta["kills"] is None
    assert delta["deaths"] is None
    assert reset is True
    # via run_experiment
    from cs2bot.experiment.runner import run_experiment
    import cs2bot.agent.runner as runner_mod
    orig=runner_mod.CaptureThread
    runner_mod.CaptureThread=_FakeCaptureThread
    try:
        cfg=load_config()
        cap=FakeCapture()
        det=FakeDetector()
        ctrl=FakeController()
        class ChangingGSI:
            def __init__(self): self.calls=0
            def latest(self):
                from cs2bot.gsi.models import GameState, Player, PlayerState, Weapon, MapInfo
                self.calls+=1
                kills = 5 if self.calls<=2 else 2  # start 5, end 2 => reset
                w=Weapon(name="weapon_ak47", type="Rifle", ammo_clip=30, ammo_reserve=90, state="active")
                ps=PlayerState(health=100)
                pl=Player(steamid="1", name="t", team="CT", state=ps, weapons={"0": w}, match_stats={"kills": kills, "deaths":0, "assists":0})
                return GameState(player=pl, map=MapInfo(name="de_dust2", round=1))
        gsi=ChangingGSI()
        t=[0.0]
        def clock(): v=t[0]; t[0]+=0.05; return v
        out_base=tmp_path / "runs2"
        out_base.mkdir(parents=True)
        summary=run_experiment(cfg=cfg, capture=cap, detector=det, controller=ctrl, gsi_server=gsi, output_base=out_base, name="reset", episodes=1, episode_seconds=0.5, pause_seconds=0, clock=clock, emergency=FakeEmergency())
        rows=list(csv.DictReader(open(list(out_base.glob("reset_*"))[0]/"episodes.csv", newline="", encoding="utf-8")))
        assert rows[0]["kills"] in ("", "None")
        assert rows[0]["stats_reset"] in ("True","true","1")
    finally:
        runner_mod.CaptureThread=orig

def test_gsi_viejo_null(tmp_path):
    # snapshot viejo >3s => null
    gsi=FakeGSIOld()
    snap=get_recent_snapshot(gsi, max_age_s=3.0, wait_s=0.2)
    # debe ser todo None porque el snapshot es viejo y espera 0.2s sin nuevo
    assert snap["kills"] is None
    # via run_experiment con GSI viejo
    from cs2bot.experiment.runner import run_experiment
    import cs2bot.agent.runner as runner_mod
    orig=runner_mod.CaptureThread
    runner_mod.CaptureThread=_FakeCaptureThread
    try:
        cfg=load_config()
        cap=FakeCapture()
        det=FakeDetector()
        ctrl=FakeController()
        t=[0.0]
        def clock(): v=t[0]; t[0]+=0.05; return v
        out_base=tmp_path / "runs3"
        out_base.mkdir(parents=True)
        summary=run_experiment(cfg=cfg, capture=cap, detector=det, controller=ctrl, gsi_server=gsi, output_base=out_base, name="old", episodes=1, episode_seconds=0.5, pause_seconds=0, clock=clock, emergency=FakeEmergency())
        rows=list(csv.DictReader(open(list(out_base.glob("old_*"))[0]/"episodes.csv", newline="", encoding="utf-8")))
        assert rows[0]["kills"] in ("", "None")
        assert rows[0]["stats_reset"] in ("False","false","0")
    finally:
        runner_mod.CaptureThread=orig

def test_damage_cambio_ronda_null(tmp_path):
    # damage solo si misma ronda
    start={"kills": 1, "deaths":0, "assists":0, "damage":10, "round":1}
    end={"kills": 1, "deaths":0, "assists":0, "damage":20, "round":2}
    delta, reset = delta_stats(start, end)
    assert delta["damage"] is None
    # misma ronda => delta ok
    end2={"kills": 1, "deaths":0, "assists":0, "damage":15, "round":1}
    delta2, _ = delta_stats(start, end2)
    assert delta2["damage"] == 5
    # via run_experiment
    from cs2bot.experiment.runner import run_experiment
    import cs2bot.agent.runner as runner_mod
    orig=runner_mod.CaptureThread
    runner_mod.CaptureThread=_FakeCaptureThread
    try:
        cfg=load_config()
        cap=FakeCapture()
        det=FakeDetector()
        ctrl=FakeController()
        class RoundChangingGSI:
            def __init__(self): self.calls=0
            def latest(self):
                from cs2bot.gsi.models import GameState, Player, PlayerState, Weapon, MapInfo
                self.calls+=1
                rnd=1 if self.calls<=2 else 2
                # damage incrementa pero ronda cambia => debe ser null
                dmg=10 if self.calls<=2 else 20
                w=Weapon(name="weapon_ak47", type="Rifle", ammo_clip=30, ammo_reserve=90, state="active")
                ps=PlayerState(health=100)
                try: ps.round_totaldmg=dmg
                except Exception: pass
                pl=Player(steamid="1", name="t", team="CT", state=ps, weapons={"0": w}, match_stats={"kills": 1, "deaths":0, "assists":0})
                gs=GameState(player=pl, map=MapInfo(name="de_dust2", round=rnd))
                gs.received_at=time.time()
                return gs
        gsi=RoundChangingGSI()
        t=[0.0]
        def clock(): v=t[0]; t[0]+=0.05; return v
        out_base=tmp_path / "runs4"
        out_base.mkdir(parents=True)
        summary=run_experiment(cfg=cfg, capture=cap, detector=det, controller=ctrl, gsi_server=gsi, output_base=out_base, name="round", episodes=1, episode_seconds=0.5, pause_seconds=0, clock=clock, emergency=FakeEmergency())
        rows=list(csv.DictReader(open(list(out_base.glob("round_*"))[0]/"episodes.csv", newline="", encoding="utf-8")))
        assert rows[0]["damage"] in ("", "None")
    finally:
        runner_mod.CaptureThread=orig

def test_n_y_media_ignora_nulls():
    rows=[
        {"kills": 2, "deaths": None, "damage": 10},
        {"kills": None, "deaths": 1, "damage": None},
        {"kills": 4, "deaths": 1, "damage": 20},
    ]
    # completar columnas para test
    for r in rows:
        for c in EPISODE_CSV_COLUMNS:
            if c not in r:
                r[c]=None
    stats=summarize_metrics(rows)
    assert stats["kills"]["n"]==2
    assert stats["kills"]["mean"]==3.0
    assert stats["kills"]["min"]==2.0
    assert stats["kills"]["max"]==4.0
    assert stats["deaths"]["n"]==2
    assert stats["damage"]["n"]==2
    # n=0 => todo null
    rows2=[{"kills": None, "deaths": None}]
    for r in rows2:
        for c in EPISODE_CSV_COLUMNS:
            if c not in r:
                r[c]=None
    stats2=summarize_metrics(rows2)
    assert stats2["kills"]["mean"] is None
    assert stats2["kills"]["n"]==0

def test_compare_n_menor_3_aviso(tmp_path):
    from cs2bot.experiment.runner import run_experiment
    import cs2bot.agent.runner as runner_mod
    orig=runner_mod.CaptureThread
    runner_mod.CaptureThread=_FakeCaptureThread
    try:
        cfg=load_config()
        cap=FakeCapture()
        det=FakeDetector()
        ctrl=FakeController()
        gsi=FakeGSIWithStats(kills=0)
        # Crear experimento con 2 episodios donde kills tiene solo 1 valor no null (otro null) => n=1 <3
        # Para forzar null en kills en un episodio, usaremos GSI que alterna reset
        class MixedGSI:
            def __init__(self): self.calls=0; self.ep=0
            def latest(self):
                from cs2bot.gsi.models import GameState, Player, PlayerState, Weapon, MapInfo
                self.calls+=1
                # ep1: start 0 end 1 => kills 1 (n=1), ep2: start 5 end 2 => reset => null (n sigue 1)
                # calls: 1:start ep1, 2:end ep1, 3:start ep2, 4:end ep2
                if self.calls==1: kills=0
                elif self.calls==2: kills=1
                elif self.calls==3: kills=5
                elif self.calls==4: kills=2
                else: kills=0
                w=Weapon(name="weapon_ak47", type="Rifle", ammo_clip=30, ammo_reserve=90, state="active")
                ps=PlayerState(health=100)
                pl=Player(steamid="1", name="t", team="CT", state=ps, weapons={"0": w}, match_stats={"kills": kills, "deaths":0, "assists":0})
                gs=GameState(player=pl, map=MapInfo(name="de_dust2", round=1))
                gs.received_at=time.time()
                return gs
        t=[0.0]
        def clock(): v=t[0]; t[0]+=0.05; return v
        out_base=tmp_path / "runs5"
        out_base.mkdir(parents=True)
        summary=run_experiment(cfg=cfg, capture=cap, detector=det, controller=ctrl, gsi_server=MixedGSI(), output_base=out_base, name="a", episodes=2, episode_seconds=0.3, pause_seconds=0, clock=clock, emergency=FakeEmergency())
        summary2=run_experiment(cfg=cfg, capture=FakeCapture(), detector=FakeDetector(), controller=FakeController(), gsi_server=FakeGSIWithStats(), output_base=out_base, name="b", episodes=2, episode_seconds=0.3, pause_seconds=0, clock=clock, emergency=FakeEmergency())
        dir_a=list(out_base.glob("a_*"))[0]
        dir_b=list(out_base.glob("b_*"))[0]
        from cs2bot.experiment.report import compare_summaries
        md=compare_summaries(dir_a, dir_b)
        # debe avisar métrica con n<3 (kills tiene n=1)
        assert "n<3" in md.lower() or "poco confiables" in md.lower()
        # también aviso episodios <3 (2 episodios)
        assert "menos de 3 episodios" in md.lower()
    finally:
        runner_mod.CaptureThread=orig
