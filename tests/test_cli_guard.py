# encoding: utf-8
"""Tests CLI exit code 2 para PerceptionGuardError."""
import pytest
from typer.testing import CliRunner
from pathlib import Path

def test_cli_run_guard_exit_2(tmp_path, monkeypatch):
    from cs2bot.main import app
    from cs2bot.agent.runner import PerceptionGuardError
    # Preparar config mínima que existe
    # Usar config real del repo
    from cs2bot.config import DEFAULT_CONFIG_PATH
    runner = CliRunner()
    # Monkeypatch run_agent_loop para que levante PerceptionGuardError
    import cs2bot.agent.runner as runner_mod
    orig = runner_mod.run_agent_loop
    def fake_run(*a, **kw):
        raise PerceptionGuardError("No llegan lecturas de getpos. En la consola del juego ejecutá: exec cs2bot_match. Verificá con: bind f6 (debe responder getpos).")
    monkeypatch.setattr(runner_mod, "run_agent_loop", fake_run)
    # También necesitamos parchear deps pesadas: capture, detector, etc para no requerir juego
    # Pero el comando run intenta inicializar ScreenCapture, GSIServer, etc. Necesitamos mockearlos
    # Simpler: testear directamente la lógica de CLI que captura PerceptionGuardError
    # Podemos invocar el comando run con mocks: monkeypatch ScreenCapture, UltralyticsBackend, etc
    import cs2bot.capture.screen as cap_mod
    import cs2bot.gsi.server as gsi_mod
    import cs2bot.vision.detector as det_mod
    import cs2bot.control.controller as ctrl_mod
    import cs2bot.control.emergency as em_mod
    # Mocks simples
    class FakeCap:
        def __init__(self,cfg): pass
        def __enter__(self): return self
        def __exit__(self,*a): pass
        def close(self): pass
    class FakeGSI:
        def __init__(self,cfg): pass
        def start(self): pass
        def stop(self): pass
        @property
        def port(self): return 3000
    class FakeBackend:
        def __init__(self,*a,**kw): pass
    class FakeDet:
        def __init__(self,*a,**kw): pass
    class FakeCtrl:
        def __init__(self,*a,**kw): pass
        def release_all(self): pass
        @property
        def _emergency(self):
            class E: triggered=False
            def start(self): pass
            def stop(self): pass
            return E()
    class FakeEmergency:
        def __init__(self,*a,**kw): pass
        def start(self): pass
        def stop(self): pass
        @property
        def triggered(self): return False
    monkeypatch.setattr(cap_mod, "ScreenCapture", FakeCap)
    monkeypatch.setattr(gsi_mod, "GSIServer", FakeGSI)
    monkeypatch.setattr(det_mod, "UltralyticsBackend", FakeBackend)
    monkeypatch.setattr(det_mod, "Detector", FakeDet)
    monkeypatch.setattr(ctrl_mod, "build_controller", lambda *a,**kw: FakeCtrl())
    monkeypatch.setattr(em_mod, "EmergencyStop", FakeEmergency)
    # También assert_safe_environment
    import cs2bot.safety as safety_mod
    monkeypatch.setattr(safety_mod, "assert_safe_environment", lambda cfg: None)
    monkeypatch.setattr(safety_mod, "is_cs2_running", lambda cfg: True)
    monkeypatch.setattr(safety_mod, "cs2_has_insecure_flag", lambda cfg: True)
    # Necesitamos calibration
    import cs2bot.agent.calibration as cal_mod
    monkeypatch.setattr(cal_mod, "resolve_counts_per_px", lambda cfg: (4.0,4.0))

    result = runner.invoke(app, ["run", "--config", str(DEFAULT_CONFIG_PATH), "--seconds", "0.5", "--dry-run"])
    # Si usamos --dry-run, la guardia se saltea, no levantará. Necesitamos sin dry-run para que levante
    # Reintentar sin dry-run
    result2 = runner.invoke(app, ["run", "--config", str(DEFAULT_CONFIG_PATH), "--seconds", "0.5"])
    # Debe ser exit 2 y mensaje exacto sin traceback
    assert result2.exit_code == 2, f"got {result2.exit_code} output {result2.output}"
    assert "No llegan lecturas de getpos" in result2.output
    assert "Traceback" not in result2.output
    # verificar código previo: antes era 1 para errores generales, ahora 2 para este
    # restaurar
    monkeypatch.setattr(runner_mod, "run_agent_loop", orig)

def test_cli_experiment_guard_exit_2(tmp_path, monkeypatch):
    from cs2bot.main import app
    from cs2bot.agent.runner import PerceptionGuardError
    from cs2bot.config import DEFAULT_CONFIG_PATH
    runner = CliRunner()
    import cs2bot.experiment.runner as exp_runner_mod
    orig_exp = exp_runner_mod.run_experiment
    def fake_exp(*a, **kw):
        raise PerceptionGuardError("No llegan lecturas de getpos. En la consola del juego ejecutá: exec cs2bot_match. Verificá con: bind f6 (debe responder getpos).")
    monkeypatch.setattr(exp_runner_mod, "run_experiment", fake_exp)
    # mocks necesarios para experiment init (similar)
    import cs2bot.capture.screen as cap_mod
    import cs2bot.gsi.server as gsi_mod
    import cs2bot.vision.detector as det_mod
    import cs2bot.control.controller as ctrl_mod
    import cs2bot.control.emergency as em_mod
    import cs2bot.safety as safety_mod
    import cs2bot.agent.calibration as cal_mod
    class FakeCap:
        def __init__(self,cfg): pass
        def __enter__(self): return self
        def __exit__(self,*a): pass
        def close(self): pass
    class FakeGSI:
        def __init__(self,cfg): pass
        def start(self): pass
        def stop(self): pass
        @property
        def port(self): return 3000
    class FakeBackend:
        def __init__(self,*a,**kw): pass
    class FakeDet:
        def __init__(self,*a,**kw): pass
    class FakeCtrl:
        def __init__(self,*a,**kw): pass
        def release_all(self): pass
        @property
        def _emergency(self):
            class E: triggered=False
            def start(self): pass
            def stop(self): pass
            def wait(self, timeout=0): return False
            @property
            def triggered(self): return False
            def wait(self,timeout=0): return False
            return E()
    class FakeEmergency:
        def __init__(self,*a,**kw): pass
        def start(self): pass
        def stop(self): pass
        @property
        def triggered(self): return False
        def wait(self,timeout=0): return False
    monkeypatch.setattr(cap_mod, "ScreenCapture", FakeCap)
    monkeypatch.setattr(gsi_mod, "GSIServer", FakeGSI)
    monkeypatch.setattr(det_mod, "UltralyticsBackend", FakeBackend)
    monkeypatch.setattr(det_mod, "Detector", FakeDet)
    monkeypatch.setattr(ctrl_mod, "build_controller", lambda *a,**kw: FakeCtrl())
    monkeypatch.setattr(em_mod, "EmergencyStop", FakeEmergency)
    monkeypatch.setattr(safety_mod, "assert_safe_environment", lambda cfg: None)
    monkeypatch.setattr(cal_mod, "resolve_counts_per_px", lambda cfg: (4.0,4.0))

    result = runner.invoke(app, ["experiment", "--name", "test", "--episodes", "1", "--episode-seconds", "1", "--config", str(DEFAULT_CONFIG_PATH)])
    assert result.exit_code == 2, f"got {result.exit_code} output {result.output}"
    assert "No llegan lecturas de getpos" in result.output
    assert "Traceback" not in result.output
    monkeypatch.setattr(exp_runner_mod, "run_experiment", orig_exp)
