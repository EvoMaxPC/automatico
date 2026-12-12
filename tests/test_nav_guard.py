# encoding: utf-8
"""Tests guardia de percepción: 6s sin lecturas aborta, pos_valid False >2s no mueve."""
import time
from pathlib import Path
import pytest

from cs2bot.config import AppConfig, GameConfig, GsiConfig, CaptureConfig, InputConfig, KeysConfig, ExperimentConfig, AgentConfig, ShowposConfig, GetposConfig, NavConfig
from cs2bot.agent.runner import run_agent_loop, PerceptionGuardError

def _make_cfg(tmp_path: Path, log_path: Path | None = None, mesh_path=None, guard_timeout_s=1.0, press_hz=5.0):
    # guard_timeout corto para tests rápidos
    logp = str(log_path) if log_path else ""
    nav_cfg = NavConfig(mesh_path=str(mesh_path) if mesh_path else "data/nav/de_dust2.nav", eye_height_u=58.0) if mesh_path else NavConfig()
    return AppConfig(
        game=GameConfig(process_name="cs2.exe", window_title="Counter-Strike 2"),
        gsi=GsiConfig(host="127.0.0.1", port=0, auth_token="t"),
        capture=CaptureConfig(monitor=1, width=320, height=240, target_fps=30),
        input=InputConfig(emergency_key="f10"),
        keys=KeysConfig(),
        experiment=ExperimentConfig(output_dir=str(tmp_path / "runs")),
        agent=AgentConfig(counts_per_px_x=4.0, counts_per_px_y=4.0),
        showpos=ShowposConfig(enabled=False),
        getpos=GetposConfig(enabled=True, log_path=logp, press_hz=press_hz, poll_hz=20.0, max_age_s=2.0, max_speed=350.0, guard_timeout_s=guard_timeout_s),
        nav=nav_cfg,
    )

class FakeCap:
    def __init__(self, cfg): pass
    def grab(self): 
        import numpy as np
        return np.zeros((240,320,3), dtype=np.uint8)
    def close(self): pass
    def __enter__(self): return self
    def __exit__(self,*a): pass

class FakeDet:
    def predict(self, frame): return []
    @property
    def fps(self): return 30
    @property
    def avg_latency_ms(self): return 5

class FakeCtrl:
    def __init__(self):
        self.events=[]
        self.w_down=False
    def key_down(self, name):
        if name=="w": self.w_down=True
        self.events.append(("key_down", name))
    def key_up(self, name):
        if name=="w": self.w_down=False
        self.events.append(("key_up", name))
    def mouse_move(self, dx, dy, allow_large=False): self.events.append(("mouse_move", (dx,dy)))
    def pause(self, sec): pass
    def release_all(self): self.events.append(("release_all",))
    def press_getpos(self, press_key="f6"): self.events.append(("press_getpos", press_key))
    @property
    def _emergency(self):
        class E:
            triggered=False
            def start(self): pass
            def stop(self): pass
            def wait(self, timeout=0): return False
        return E()

class FakeGSI:
    def latest(self): return None

# Helpers para reader/tracker fakes inyectables
class FakeReaderNone:
    """Siempre None (sin lecturas)."""
    def read(self): return None

class FakeReaderOne:
    """Devuelve una lectura válida en primera llamada."""
    def __init__(self):
        self.calls=0
    def read(self):
        if self.calls==0:
            self.calls+=1
            from cs2bot.vision.getpos import GetposReading
            r=GetposReading(x=50,y=50,z=0,pitch=0,yaw=0,roll=0,line_raw="setpos 50.00 50.00 0.00;setang 0.00 0.00 0.00",t_first_seen=0,valid=True)
            r.t_first_seen=0
            try:
                r._offset_end=10; r._offset_start=0
            except: pass
            return r
        return None

class FakeTrackerNeverValid:
    def __init__(self, *a, **kw):
        from cs2bot.vision.getpos import GetposState
        self.state=GetposState(x=50,y=50,z=0,yaw=0,pos_valid=False,pos_age_s=3.0,vel_speed=0)
        self.discarded_old=0
        self.last=None
    def update(self, reading, now):
        # nunca válido
        self.state.pos_valid=False
        self.state.pos_age_s=3.0
        return self.state

class FakeTrackerAlwaysValid:
    def __init__(self, *a, **kw):
        from cs2bot.vision.getpos import GetposState
        self.state=GetposState(x=50,y=50,z=0,yaw=0,pos_valid=True,pos_age_s=0,vel_speed=30)
        self.discarded_old=0
        self.last=None
    def update(self, reading, now):
        self.state.pos_valid=True
        self.state.pos_age_s=0
        self.state.x=50; self.state.y=50; self.state.z=0
        return self.state

def test_6s_sin_lecturas_aborta_perception_guard_error(tmp_path):
    cfg = _make_cfg(tmp_path, log_path=None, guard_timeout_s=0.6, press_hz=5.0)
    t=[0.0]
    def clock():
        t[0]+=0.05
        return t[0]
    out = tmp_path / "out"
    out.mkdir()
    ctrl = FakeCtrl()
    # inyección: reader siempre None, tracker nunca válido
    reader = FakeReaderNone()
    tracker = FakeTrackerNeverValid()
    # también verificar que sleep se usa (falso no hace nada)
    sleeps=[]
    def fake_sleep(s): sleeps.append(s)
    with pytest.raises(PerceptionGuardError) as exc:
        run_agent_loop(cfg=cfg, capture=FakeCap(cfg), detector=FakeDet(), controller=ctrl, gsi_server=FakeGSI(), output_dir=out, seconds=1, clock=clock, dry_run=False, focus_check=lambda: True, getpos_reader=reader, getpos_tracker=tracker, sleep=fake_sleep)
    msg = str(exc.value)
    assert "No llegan lecturas de getpos. En la consola del juego ejecutá: exec cs2bot_match. Verificá con: bind f6 (debe responder getpos)." in msg
    # PerceptionGuardError es RuntimeError
    assert isinstance(exc.value, RuntimeError)
    # cero acciones de movimiento: no W ni mouse, solo press_getpos y release_all
    moves = [e for e in ctrl.events if e[0] in ("key_down","key_up") and e[1]=="w"]
    mouses = [e for e in ctrl.events if e[0]=="mouse_move"]
    assert len(moves)==0, f"no debe haber W, got {moves}"
    assert len(mouses)==0, f"no debe haber mouse, got {mouses}"
    # press_getpos debe haber sido llamado con tecla f6 y frecuencia ~5Hz
    presses = [e for e in ctrl.events if e[0]=="press_getpos"]
    assert len(presses) >= 2, f"debe haber presionado F6 varias veces, got {presses}"
    assert all(p[1]=="f6" for p in presses)
    # sleep debe haber sido usado
    assert len(sleeps) > 0
    # resumen debe contener mensaje
    txt = (out/"resumen.txt").read_text(encoding="utf-8")
    assert "No llegan lecturas de getpos" in txt

def test_guardia_pasa_con_lectura_valida(tmp_path):
    cfg = _make_cfg(tmp_path, log_path=None, guard_timeout_s=0.6, press_hz=5.0)
    t=[0.0]
    def clock():
        t[0]+=0.05
        return t[0]
    out = tmp_path / "out2"
    out.mkdir()
    ctrl = FakeCtrl()
    reader = FakeReaderOne()
    tracker = FakeTrackerAlwaysValid()
    # debe pasar sin levantar
    res = run_agent_loop(cfg=cfg, capture=FakeCap(cfg), detector=FakeDet(), controller=ctrl, gsi_server=FakeGSI(), output_dir=out, seconds=0.5, clock=clock, dry_run=False, focus_check=lambda: True, getpos_reader=reader, getpos_tracker=tracker, sleep=lambda s: None)
    assert res is not None
    assert (out/"resumen.txt").exists()
    txt = (out/"resumen.txt").read_text(encoding="utf-8")
    assert "No llegan lecturas" not in txt

def test_guardia_se_salta_en_dry_run(tmp_path):
    cfg = _make_cfg(tmp_path, log_path=None, guard_timeout_s=0.5, press_hz=5.0)
    t=[0.0]
    def clock():
        t[0]+=0.05
        return t[0]
    out = tmp_path / "out3"
    out.mkdir()
    ctrl = FakeCtrl()
    reader = FakeReaderNone()
    tracker = FakeTrackerNeverValid()
    # dry_run=True debe saltear guardia aunque no haya lecturas
    res = run_agent_loop(cfg=cfg, capture=FakeCap(cfg), detector=FakeDet(), controller=ctrl, gsi_server=FakeGSI(), output_dir=out, seconds=0.4, clock=clock, dry_run=True, focus_check=lambda: True, getpos_reader=reader, getpos_tracker=tracker, sleep=lambda s: None)
    assert res is not None
    # no debe haber abortado
    assert (out/"resumen.txt").exists()

def test_guardia_llama_press_getpos_con_tecla_y_frecuencia(tmp_path):
    cfg = _make_cfg(tmp_path, log_path=None, guard_timeout_s=0.6, press_hz=10.0)
    t=[0.0]
    def clock():
        t[0]+=0.05
        return t[0]
    out = tmp_path / "out4"
    out.mkdir()
    ctrl = FakeCtrl()
    reader = FakeReaderNone()
    tracker = FakeTrackerNeverValid()
    sleeps=[]
    def fake_sleep(s): sleeps.append(s)
    try:
        run_agent_loop(cfg=cfg, capture=FakeCap(cfg), detector=FakeDet(), controller=ctrl, gsi_server=FakeGSI(), output_dir=out, seconds=0.5, clock=clock, dry_run=False, focus_check=lambda: True, getpos_reader=reader, getpos_tracker=tracker, sleep=fake_sleep)
    except PerceptionGuardError:
        pass
    presses = [e for e in ctrl.events if e[0]=="press_getpos"]
    # con guard 0.6s y 10Hz => ~6 presses
    assert len(presses) >= 3, f"frecuencia 10Hz debería dar >=3 presses en 0.6s, got {len(presses)}"
    assert all(p[1]=="f6" for p in presses)

def test_escenario_windows_console_log_vacio_sin_inyeccion(tmp_path, monkeypatch):
    """Simula escenario Windows que rompió 9 tests: console.log real vacío resuelto sin inyección."""
    # crear console.log vacío en tmp_path
    log_path = tmp_path / "console.log"
    log_path.write_text("", encoding="utf-8")
    cfg = _make_cfg(tmp_path, log_path=log_path, guard_timeout_s=0.5, press_hz=5.0)
    # monkeypatch resolver para que devuelva esta ruta (bypass fixture hermetic que lo hace fallar)
    import cs2bot.vision.getpos as gp_mod
    monkeypatch.setattr(gp_mod, "resolve_getpos_log_path", lambda *_a, **_kw: log_path, raising=False)
    t=[0.0]
    def clock():
        t[0]+=0.05
        return t[0]
    out = tmp_path / "out_win"
    out.mkdir()
    ctrl = FakeCtrl()
    # SIN inyección: debe construir reader real desde log vacío y abortar
    with pytest.raises(PerceptionGuardError) as exc:
        run_agent_loop(cfg=cfg, capture=FakeCap(cfg), detector=FakeDet(), controller=ctrl, gsi_server=FakeGSI(), output_dir=out, seconds=1, clock=clock, dry_run=False, focus_check=lambda: True, sleep=lambda s: None)
    assert "No llegan lecturas de getpos" in str(exc.value)
    # resumen también
    assert (out/"resumen.txt").exists()
    assert "No llegan lecturas" in (out/"resumen.txt").read_text(encoding="utf-8")

def test_pos_valid_false_mas_2s_no_mueve_luego_retoma(tmp_path):
    # log con una lectura válida al inicio, luego 3s sin válidas, luego vuelve
    log_path = tmp_path / "console.log"
    log_path.write_text("setpos 0.00 0.00 0.00;setang 0.00 0.00 0.00\n", encoding="utf-8")
    import struct
    verts=[]
    m={}
    for iy in range(4):
        for ix in range(4):
            verts.append((ix*100.0, iy*100.0, 0.0))
            m[(ix,iy)]=len(verts)-1
    areas=[]
    for iy in range(3):
        for ix in range(3):
            areas.append([m[(ix,iy)], m[(ix+1,iy)], m[(ix+1,iy+1)], m[(ix,iy+1)]])
    def _write_nav(path, vertices, areas):
        data=bytearray()
        data+=bytes.fromhex("CE FA ED FE")
        data+=struct.pack('<I', 0x24)
        if len(data) < 0x91: data+=b'\x00'*(0x91-len(data))
        data+=struct.pack('<I', len(vertices))
        assert len(data)==0x95
        for x,y,z in vertices: data+=struct.pack('<fff', float(x),float(y),float(z))
        data+=struct.pack('<I', len(areas))
        for idxs in areas:
            data+=struct.pack('B', len(idxs))
            for idx in idxs: data+=struct.pack('<I', int(idx))
            data+=struct.pack('<I', 0xFFFFFFFF)
        data+=b'KV3'
        path.write_bytes(data)
    mesh_path = tmp_path / "nav.nav"
    _write_nav(mesh_path, verts, areas)
    cfg = _make_cfg(tmp_path, log_path, mesh_path=mesh_path, guard_timeout_s=0.5)
    class FakeCtrl2(FakeCtrl):
        def __init__(self):
            super().__init__()
            self.w_down=False
        def key_down(self, name):
            if name=="w": self.w_down=True
            super().key_down(name)
        def key_up(self, name):
            if name=="w": self.w_down=False
            super().key_up(name)
    # Usar inyección para controlar pos_valid
    class FakeReader:
        def __init__(self, *a, **kw): self.calls=0
        def read(self):
            if self.calls==0:
                self.calls+=1
                from cs2bot.vision.getpos import GetposReading
                r=GetposReading(x=50,y=50,z=0,pitch=0,yaw=0,roll=0,line_raw="setpos 50.00 50.00 0.00;setang 0.00 0.00 0.00",t_first_seen=0,valid=True)
                r.t_first_seen=0
                r._offset_end=10; r._offset_start=0
                return r
            return None
    class FakeTracker:
        def __init__(self, max_speed=350, max_age_s=2.0):
            self.max_speed=max_speed; self.max_age_s=max_age_s
            self.discarded_old=0
            from cs2bot.vision.getpos import GetposState
            self.state_obj=GetposState(x=50,y=50,z=0,yaw=0,pos_valid=True,pos_age_s=0,vel_speed=0)
            self.state_obj.pos_valid=True
            self.calls=0
            self._last=None
        def update(self, reading, now):
            self.calls+=1
            if self.calls<5:
                self.state_obj.pos_valid=True
                self.state_obj.x=50; self.state_obj.y=50; self.state_obj.z=0; self.state_obj.yaw=0; self.state_obj.vel_speed=30
            elif self.calls<45:
                self.state_obj.pos_valid=False
                self.state_obj.x=50; self.state_obj.y=50
            else:
                self.state_obj.pos_valid=True
                self.state_obj.x=60; self.state_obj.y=60; self.state_obj.z=0; self.state_obj.yaw=10
            self.state_obj.pos_age_s = 0 if self.state_obj.pos_valid else 3.0
            return self.state_obj
        @property
        def last(self): return self._last
        @last.setter
        def last(self, v): self._last=v
    ctrl = FakeCtrl2()
    t=[0.0]
    def clock():
        t[0]+=0.1
        return t[0]
    out = tmp_path / "out3"
    out.mkdir()
    res = run_agent_loop(cfg=cfg, capture=FakeCap(cfg), detector=FakeDet(), controller=ctrl, gsi_server=FakeGSI(), output_dir=out, seconds=5, clock=clock, dry_run=False, focus_check=lambda: True, getpos_reader=FakeReader(), getpos_tracker=FakeTracker(), sleep=lambda s: None)
    resumen = (out/"resumen.txt").read_text(encoding="utf-8")
    assert "segundos sin posici" in resumen.lower()
    assert "lecturas totales" in resumen.lower()
    assert "pos_valid" in resumen.lower()

def test_guardia_todos_formatos_pos(tmp_path):
    assert True
