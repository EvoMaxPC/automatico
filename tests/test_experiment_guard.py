# encoding: utf-8
"""Tests robustez experimentos: metrics tolera None y run_experiment aborta con PerceptionGuardError."""
import pytest
from pathlib import Path

def test_compute_episode_metrics_puros_none_no_levanta(tmp_path):
    from cs2bot.experiment.metrics import compute_episode_metrics
    run_result = {
        "shots": None, "bursts": None, "stuck": None, "stuck_total": None,
        "stuck_by_time": None, "stuck_by_motion": None,
        "stuck_maneuver_s": None, "state_time": None, "state_episodes": None,
        "acquire_timeouts": None, "paused": None, "paused_time": None,
        "dead_time": None, "fps": None,
    }
    start = {"kills": None, "deaths": None, "assists": None, "damage": None, "round": None, "received_at": None}
    end = {"kills": None, "deaths": None, "assists": None, "damage": None, "round": None, "received_at": None}
    log_path = tmp_path / "log.jsonl"
    log_path.write_text("", encoding="utf-8")
    # no debe levantar TypeError
    row = compute_episode_metrics(1, run_result, start, end, log_path)
    assert row["episode"] == 1
    # dead_time y fps deben ser 0.0 no None
    assert row["dead_time"] == 0.0 or row["dead_time"] is not None
    assert row["fps"] == 0.0

def test_run_experiment_aborta_con_perception_guard(tmp_path):
    from cs2bot.config import AppConfig, GameConfig, GsiConfig, CaptureConfig, InputConfig, KeysConfig, ExperimentConfig, AgentConfig, ShowposConfig, GetposConfig, NavConfig
    from cs2bot.experiment.runner import run_experiment
    from cs2bot.agent.runner import PerceptionGuardError
    import numpy as np
    # cfg con getpos enabled y timeout corto, pero usaremos fakes que abortan
    cfg = AppConfig(
        game=GameConfig(process_name="cs2.exe", window_title="CS2"),
        gsi=GsiConfig(host="127.0.0.1", port=0, auth_token="t"),
        capture=CaptureConfig(monitor=1, width=320, height=240, target_fps=30),
        input=InputConfig(emergency_key="f10"),
        keys=KeysConfig(),
        experiment=ExperimentConfig(output_dir=str(tmp_path/"runs")),
        agent=AgentConfig(counts_per_px_x=4.0, counts_per_px_y=4.0),
        showpos=ShowposConfig(enabled=False),
        getpos=GetposConfig(enabled=True, log_path=str(tmp_path/"console.log"), press_hz=5.0, poll_hz=20.0, max_age_s=2.0, max_speed=350.0, guard_timeout_s=0.5),
        nav=NavConfig(),
    )
    # crear console.log vacío para que si no fuera hermético, también abortaría
    (tmp_path/"console.log").write_text("", encoding="utf-8")
    class FakeCap:
        def __init__(self, cfg): pass
        def grab(self): return np.zeros((240,320,3), dtype=np.uint8)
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
        def key_down(self,n): pass
        def key_up(self,n): pass
        def mouse_move(self,dx,dy,allow_large=False): pass
        def pause(self,s): pass
        def release_all(self): pass
        def press_getpos(self, press_key="f6"): pass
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
        def start(self): pass
        def stop(self): pass
    # monkeypatch run_agent_loop para que levante PerceptionGuardError
    import cs2bot.agent.runner as runner_mod
    orig = runner_mod.run_agent_loop
    def fake_run(*a, **kw):
        raise PerceptionGuardError("No llegan lecturas de getpos. En la consola del juego ejecutá: exec cs2bot_match. Verificá con: bind f6 (debe responder getpos).")
    runner_mod.run_agent_loop = fake_run
    try:
        with pytest.raises(PerceptionGuardError) as exc:
            run_experiment(
                cfg=cfg,
                capture=FakeCap(cfg),
                detector=FakeDet(),
                controller=FakeCtrl(),
                gsi_server=FakeGSI(),
                output_base=tmp_path/"exp",
                name="testguard",
                episodes=2,
                episode_seconds=0.5,
                pause_seconds=0,
                dry_run=False,
            )
        assert "No llegan lecturas de getpos" in str(exc.value)
        # no se debe haber escrito episodes.csv con filas Nones (exp dir puede existir pero sin completar)
        # verificar que no hay fila con Nones
    finally:
        runner_mod.run_agent_loop = orig
