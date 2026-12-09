"""Tests Parte A: arreglo atasco commit 1675474 + ammo_clip None."""
import json
import random
import time
from pathlib import Path

import numpy as np

from cs2bot.config import AgentConfig, load_config
from cs2bot.agent.policy import Policy, StateName
from cs2bot.agent.state import AgentState
from cs2bot.vision.detector import Detection
from cs2bot.agent.tracker import Track

# helper to make runner use many frames despite fake clock: patch CaptureThread
class _FakeCaptureThread:
    def __init__(self, capture, clock=None):
        self.capture = capture
        self.clock = clock or (lambda: 0)
        self._fid = 0
    def start(self): pass
    def stop(self): pass
    def get_latest(self):
        try:
            frame = self.capture.grab()
        except Exception:
            return None
        t = self.clock()
        self._fid += 1
        return frame, t, self._fid


def _alive_state(ammo_clip=30):
    return AgentState(alive=True, health=100, ammo_clip=ammo_clip, ammo_reserve=90, weapon_name="weapon_ak47", round_phase="live", is_stale=False, has_gsi=True, received_at=0)

# helpers for fake capture/detector/controller/gsi

class FakeCapture:
    def __init__(self, frames=None):
        if frames is None:
            self.frames = [np.zeros((720,1280,3), dtype=np.uint8) for _ in range(100)]
        else:
            self.frames = frames
        self.idx = 0
    def grab(self):
        f = self.frames[self.idx % len(self.frames)]
        self.idx += 1
        return f
    def close(self):
        pass

class FakeDetector:
    def __init__(self, dets_per_call=None):
        self.dets_per_call = dets_per_call or []
        self.calls = 0
    def predict(self, frame):
        if self.calls < len(self.dets_per_call):
            res = self.dets_per_call[self.calls]
        else:
            res = []
        self.calls += 1
        return res

class FakeController:
    def __init__(self):
        self.events = []
    def key_down(self, n): self.events.append(("key_down", n))
    def key_up(self, n): self.events.append(("key_up", n))
    def tap(self, *a, **k): self.events.append(("tap", a[0] if a else k))
    def mouse_move(self, dx, dy): self.events.append(("mouse_move", (dx, dy)))
    def click(self, *a, **k): self.events.append(("click", a))
    def release_all(self): self.events.append(("release_all", None))
    @property
    def _emergency(self):
        class E:
            def stop(self): pass
        return E()

class FakeGSI:
    def __init__(self, ammo_clip=30, health=100):
        self.ammo_clip = ammo_clip
        self.health = health
    def latest(self):
        from cs2bot.gsi.models import GameState, Player, PlayerState, Weapon
        w = Weapon(name="weapon_ak47", type="Rifle", ammo_clip=self.ammo_clip, ammo_reserve=90, state="active")
        ps = PlayerState(health=self.health)
        pl = Player(steamid="1", name="t", team="CT", state=ps, weapons={"0": w}, match_stats={})
        return GameState(player=pl)


def test_a_pared_estatica_detecta_atasco_y_cuenta(tmp_path):
    """a) pared estática con forward=true -> atasco antes de stuck_time+ margen y STUCK_MANEUVER."""
    # config rápida para test: stuck_time 1.0, patrol_max grande, sin giro aleatorio (max 30)
    cfg = AgentConfig(stuck_time_s=1.0, stuck_motion_thresh=2.5, patrol_max_straight_s=30, patrol=load_config().agent.patrol)
    # forzar intervalos largos para que no haya giro aleatorio
    cfg = cfg.model_copy(update={"patrol": cfg.patrol.model_copy(update={"turn_interval_s": [10, 10], "strafe_interval_s": [10, 10]})})
    # también stuck_diff_threshold viejo no usado pero igual
    t = [0.0]
    def clock():
        return t[0]
    rng = random.Random(0)
    policy = Policy(cfg, load_config().keys, rng=rng, clock=clock)
    alive = _alive_state()
    # simular PATROL forward sin giro con motion bajo 1.0
    # primero inicializar estado PATROL con forward
    # haremos loop con motion bajo
    found = False
    found_t = None
    for i in range(40):
        # policy.update con motion_score bajo
        act = policy.update(alive, [], [], None, frame_t=t[0], diff_history=[1.0], motion_score=1.0)
        if act.state == "STUCK_MANEUVER":
            found = True
            found_t = t[0]
            # verificar secuencia nueva: primer frame retrocede (backward) sin giro aún
            assert act.backward is True
            # mouse_dx puede ser 0 en fase retreat; validar que secuencia completa incluya giro posterior
            # avanzar 0.4s para llegar a fase turn y verificar giro
            t[0] += 0.5
            act2 = policy.update(alive, [], [], None, frame_t=t[0], diff_history=[1.0], motion_score=1.0)
            assert act2.state == "STUCK_MANEUVER"
            assert act2.mouse_dx != 0, "fase turn debe tener mouse_dx"
            assert getattr(act2, "is_large_turn", False) is True
            break
        # avanzar tiempo 0.1s
        t[0] += 0.1
    assert found, "debe detectar atasco con pared estática"
    # debe ser antes de stuck_time + 0.5 margen (1.5s)
    assert found_t <= 1.0 + 0.5, f"atasco tardío {found_t}"
    # también verificar que policy contabiliza? el conteo lo hace runner, pero policy debe generar STUCK
    # ahora probar vía run_agent_loop que cuenta en resumen
    # crear frames estáticos (todos iguales -> motion bajo)
    static_frame = np.zeros((720,1280,3), dtype=np.uint8) + 50
    cap = FakeCapture(frames=[static_frame]*50)
    det = FakeDetector(dets_per_call=[[]]*50)
    ctrl = FakeController()
    gsi = FakeGSI()
    from cs2bot.agent.runner import run_agent_loop
    out_dir = tmp_path / "atasco_static"
    fake_t2 = [0.0]
    def clock2():
        # avanzar 0.05 por frame, total 3.0s => 60 frames
        v = fake_t2[0]
        fake_t2[0] += 0.05
        return v
    cfg_full = load_config()
    cfg_full = cfg_full.model_copy(update={"agent": cfg_full.agent.model_copy(update={"stuck_time_s": 1.0, "patrol_max_straight_s": 30})})
    import cs2bot.agent.runner as runner_mod
    orig_ct = runner_mod.CaptureThread
    runner_mod.CaptureThread = _FakeCaptureThread
    try:
        result = run_agent_loop(cfg=cfg_full, capture=cap, detector=det, controller=ctrl, gsi_server=gsi, output_dir=out_dir, seconds=3.0, dry_run=True, emergency=type("E",(),{"triggered": False})(), clock=clock2, focus_check=lambda: True)
    finally:
        runner_mod.CaptureThread = orig_ct
    txt = (out_dir / "resumen.txt").read_text(encoding="utf-8")
    assert "Atascos:" in txt
    assert "stuck_total:" in txt
    assert "stuck_by_time:" in txt
    assert "stuck_by_motion:" in txt
    assert "stuck_maneuver_s:" in txt
    # debe contar al menos 1
    # buscar línea
    for line in txt.splitlines():
        if line.startswith("Atascos:"):
            cnt = int(line.split(":")[1].strip())
            assert cnt >= 1, f"esperaba al menos 1 atasco, got {cnt}"
        if line.startswith("stuck_total:"):
            assert int(line.split(":")[1].strip()) >= 1
        if line.startswith("stuck_by_motion:"):
            assert int(line.split(":")[1].strip()) >= 1
        if "atascos_por_tiempo" in line:
            # alias para stuck_by_time, en este caso es por motion => 0
            assert int(line.split(":")[1].strip()) >= 0
    assert result["stuck"] >= 1
    assert result["stuck_total"] >= 1
    assert result["stuck_by_motion"] >= 1
    assert result["stuck_by_time"] >= 0
    assert result["stuck_maneuver_s"] >= 0
    # by_motion = total - by_time
    assert result["stuck_by_motion"] == result["stuck_total"] - result["stuck_by_time"]

def test_b_escena_con_movimiento_no_atasco():
    """b) con movimiento no se detecta atasco."""
    cfg = AgentConfig(stuck_time_s=1.0, stuck_motion_thresh=2.5, patrol_max_straight_s=30, patrol=load_config().agent.patrol)
    cfg = cfg.model_copy(update={"patrol": cfg.patrol.model_copy(update={"turn_interval_s": [10, 10], "strafe_interval_s": [10, 10]})})
    t = [0.0]
    def clock():
        return t[0]
    policy = Policy(cfg, load_config().keys, rng=random.Random(0), clock=clock)
    alive = _alive_state()
    for i in range(30):
        act = policy.update(alive, [], [], None, frame_t=t[0], diff_history=[10.0], motion_score=10.0)
        assert act.state != "STUCK_MANEUVER", f"no debe atascarse con movimiento en t={t[0]}"
        t[0] += 0.1
    # también con runner: frames con movimiento (ruido) no debe atascarse rápido por motion, pero podría por tiempo recto si dejamos 8s
    # con patrol_max 100, no
    static = np.zeros((720,1280,3), dtype=np.uint8)
    moving = []
    for i in range(50):
        # frame con ruido aleatorio distinto => motion alto
        moving.append(np.random.randint(0,255,(720,1280,3), dtype=np.uint8))
    cap = FakeCapture(frames=moving)
    det = FakeDetector()
    ctrl = FakeController()
    gsi = FakeGSI()
    from cs2bot.agent.runner import run_agent_loop
    out_dir = Path("/tmp") / "tmp_b_test_b"  # use tmp_path not available here, use temp
    import tempfile, pathlib
    with tempfile.TemporaryDirectory() as tmp:
        out = pathlib.Path(tmp) / "run"
        t2 = [0.0]
        def clock2():
            v=t2[0]; t2[0]+=0.05; return v
        cfg_full = load_config().model_copy(update={"agent": load_config().agent.model_copy(update={"stuck_time_s":1.0, "patrol_max_straight_s":30})})
        import cs2bot.agent.runner as runner_mod
        orig_ct = runner_mod.CaptureThread
        runner_mod.CaptureThread = _FakeCaptureThread
        try:
            result = run_agent_loop(cfg=cfg_full, capture=cap, detector=det, controller=ctrl, gsi_server=gsi, output_dir=out, seconds=2.0, dry_run=True, emergency=type("E",(),{"triggered": False})(), clock=clock2, focus_check=lambda: True)
        finally:
            runner_mod.CaptureThread = orig_ct
        assert result["stuck"] == 0

def test_c_patrol_recto_forza_giro(tmp_path):
    """c) PATROL recto > patrol_max_straight_s sin giro -> giro forzado."""
    cfg = AgentConfig(stuck_time_s=10.0, stuck_motion_thresh=2.5, patrol_max_straight_s=1.0, patrol=load_config().agent.patrol)
    cfg = cfg.model_copy(update={"patrol": cfg.patrol.model_copy(update={"turn_interval_s": [10, 10], "strafe_interval_s": [10, 10]})})
    t=[0.0]
    def clock(): return t[0]
    policy = Policy(cfg, load_config().keys, rng=random.Random(1), clock=clock)
    alive=_alive_state()
    found=False
    for i in range(30):
        # motion alto para no disparar por motion, pero tiempo recto sí
        act = policy.update(alive, [], [], None, frame_t=t[0], diff_history=[10.0], motion_score=10.0)
        if act.state == "STUCK_MANEUVER":
            found=True
            # secuencia nueva: primer frame es retreat backward
            assert act.backward is True
            t[0] += 0.5
            act2 = policy.update(alive, [], [], None, frame_t=t[0], diff_history=[10.0], motion_score=10.0)
            assert act2.state == "STUCK_MANEUVER"
            assert act2.mouse_dx != 0
            break
        t[0]+=0.1
    assert found, "debe forzar giro por tiempo recto"
    # verificar vía runner que cuenta en atascos_por_tiempo
    # frames estáticos pero con motion alto (para que no sea por stuck_time, sino por tiempo recto)
    # usaremos moving frames pero con patrol_max corto
    moving = [np.random.randint(0,255,(720,1280,3), dtype=np.uint8) for _ in range(50)]
    cap=FakeCapture(frames=moving)
    det=FakeDetector()
    ctrl=FakeController()
    gsi=FakeGSI()
    from cs2bot.agent.runner import run_agent_loop
    out=tmp_path / "c_recto"
    t2=[0.0]
    def clock2():
        v=t2[0]; t2[0]+=0.05; return v
    cfg_full = load_config().model_copy(update={"agent": load_config().agent.model_copy(update={"stuck_time_s":10.0, "patrol_max_straight_s":1.0})})
    import cs2bot.agent.runner as runner_mod
    orig_ct = runner_mod.CaptureThread
    runner_mod.CaptureThread = _FakeCaptureThread
    try:
        result = run_agent_loop(cfg=cfg_full, capture=cap, detector=det, controller=ctrl, gsi_server=gsi, output_dir=out, seconds=2.5, dry_run=True, emergency=type("E",(),{"triggered": False})(), clock=clock2, focus_check=lambda: True)
    finally:
        runner_mod.CaptureThread = orig_ct
    txt=(out / "resumen.txt").read_text(encoding="utf-8")
    assert "atascos_por_tiempo" in txt
    assert "stuck_total:" in txt
    assert "stuck_by_time:" in txt
    assert "stuck_by_motion:" in txt
    assert result["stuck"] >= 1
    assert result["stuck_total"] >= 1
    assert result["stuck_by_time"] >= 1

def test_d_strafe_while_firing(tmp_path):
    """d) strafe_while_firing false no mueve lateral mientras fire=true."""
    # crear detección centrada para que dispare: aim_y = y1+0.18*h debe ser ~360
    # elegir h=40 => y1=360-0.18*40=352.8, y2=392.8, x centro 640 => x1=620 x2=660
    det_center = Detection(cls=0, name="ct", conf=0.9, x1=620, y1=352.8, x2=660, y2=392.8) # center 640,360, w40 h40 => tol 7 => fire true
    from cs2bot.agent.aim import should_fire
    cfg_base = load_config()
    # verificar que dispara
    assert should_fire(det_center, cfg_base.agent.crosshair_xy, cfg_base.agent.aim_height_frac, cfg_base.agent.fire_tolerance_frac, cfg_base.agent.fire_min_tolerance_px) is True
    track = Track(id=1, det=det_center, hits=5, misses=0, confirmed=True)
    # con strafe false
    cfg_false = AgentConfig(strafe_while_firing=False)
    t=[0.0]
    def clock(): return t[0]
    policy_false = Policy(cfg_false, load_config().keys, rng=random.Random(0), clock=clock)
    alive=_alive_state()
    # primer frame puede no strafe por timer 0.4, segundo sí pero debe suprimirse
    t[0]=0.0
    act = policy_false.update(alive, [track], [], track, frame_t=0.0)
    assert act.fire is True
    assert act.left is False and act.right is False, "con strafe false no debe moverse lateral mientras fire"
    t[0]=0.5
    act2 = policy_false.update(alive, [track], [], track, frame_t=0.5)
    assert act2.fire is True
    assert act2.left is False and act2.right is False
    # con strafe true sí permite
    cfg_true = AgentConfig(strafe_while_firing=True)
    policy_true = Policy(cfg_true, load_config().keys, rng=random.Random(0), clock=lambda: 1.0)
    # avanzar clock para que strafe timer active
    policy_true.last_engage_strafe_t = 0.0
    act3 = policy_true.update(alive, [track], [], track, frame_t=1.0)
    # puede ser left o right después de 0.4s, debe haber alguno en secuencia
    # hacer loop hasta que aparezca
    found=False
    for step in range(5):
        t_val = 1.0 + step*0.5
        policy_true.clock = lambda t_val=t_val: t_val
        act = policy_true.update(alive, [track], [], track, frame_t=t_val)
        if act.left or act.right:
            found=True
            break
    assert found, "con strafe true debe permitir movimiento lateral"

def test_e_log_y_resumen_contienen_campos(tmp_path):
    """e) log.jsonl contiene motion_score etc y resumen.txt atascos_por_tiempo y racha."""
    cfg = load_config()
    # usar frames variados para que motion_score se calcule
    frames = [np.random.randint(0,255,(720,1280,3), dtype=np.uint8) for _ in range(40)]
    cap=FakeCapture(frames=frames)
    det=FakeDetector(dets_per_call=[[]]*40)
    ctrl=FakeController()
    gsi=FakeGSI()
    from cs2bot.agent.runner import run_agent_loop
    out=tmp_path / "e_log"
    t=[0.0]
    def clock():
        v=t[0]; t[0]+=0.05; return v
    import cs2bot.agent.runner as runner_mod
    orig_ct = runner_mod.CaptureThread
    runner_mod.CaptureThread = _FakeCaptureThread
    try:
        result = run_agent_loop(cfg=cfg, capture=cap, detector=det, controller=ctrl, gsi_server=gsi, output_dir=out, seconds=1.0, dry_run=True, emergency=type("E",(),{"triggered": False})(), clock=clock, focus_check=lambda: True)
    finally:
        runner_mod.CaptureThread = orig_ct
    logp = out / "log.jsonl"
    assert logp.exists()
    lines = logp.read_text(encoding="utf-8").strip().split("\n")
    assert len(lines)>0
    for l in lines:
        entry = json.loads(l)
        assert "motion_score" in entry, "falta motion_score"
        assert "stuck_candidate" in entry
        assert "stuck_accum_s" in entry
    txt=(out / "resumen.txt").read_text(encoding="utf-8")
    assert "atascos_por_tiempo" in txt
    assert "stuck_total:" in txt
    assert "max_racha_PATROL_forward_motion_bajo_umbral_s" in txt

def test_ammo_clip_cero_dispara_reload():
    """ammo_clip=0 dispara reload."""
    cfg=load_config()
    policy=Policy(cfg.agent, cfg.keys, rng=random.Random(0))
    alive_zero = _alive_state(ammo_clip=0)
    act = policy.update(alive_zero, [], [], None, frame_t=0)
    assert act.reload is True
    assert policy.state == StateName.RELOAD
    # debe permanecer en RELOAD 2s
    t=[0.0]
    policy2=Policy(cfg.agent, cfg.keys, rng=random.Random(0), clock=lambda: t[0])
    policy2.update(alive_zero, [], [], None, frame_t=t[0])
    t[0]=0.5
    act2 = policy2.update(alive_zero, [], [], None, frame_t=t[0])
    assert act2.reload is True

def test_ammo_clip_none_no_rompe_ni_spamea():
    """ammo_clip=None (GSI viejo/faltante) no rompe ni spamea reload."""
    cfg=load_config()
    policy=Policy(cfg.agent, cfg.keys, rng=random.Random(0))
    alive_none = _alive_state(ammo_clip=None)
    # no debe lanzar excepción y no debe ir a RELOAD
    act = policy.update(alive_none, [], [], None, frame_t=0)
    assert act.reload is False
    assert policy.state != StateName.RELOAD
    # repetir varios frames, nunca debe spamear
    for i in range(5):
        act = policy.update(alive_none, [], [], None, frame_t=i*0.1)
        assert act.reload is False

def test_ammo_clip_none_con_blanco_no_reload():
    """Con blanco confirmado y ammo None, no reload."""
    cfg=load_config()
    policy=Policy(cfg.agent, cfg.keys, rng=random.Random(0))
    alive_none = _alive_state(ammo_clip=None)
    det = Detection(0,"ct",0.9,600,340,700,440)
    tr = Track(id=1, det=det, hits=2, confirmed=True)
    act = policy.update(alive_none, [tr], [], tr, frame_t=0)
    # debe ir a ENGAGE, no RELOAD
    assert act.reload is False
    assert policy.state == StateName.ENGAGE
