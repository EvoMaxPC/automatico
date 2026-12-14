"""CLI del experimento cs2bot."""

from __future__ import annotations

import logging
import platform
import signal
import threading
import time
from datetime import datetime
from pathlib import Path

import typer

from cs2bot import __version__
from cs2bot.config import (
    DEFAULT_CONFIG_PATH,
    PROJECT_ROOT,
    AppConfig,
    ConfigError,
    load_config,
)
from cs2bot.gsi.cfg import GSI_CFG_FILENAME, write_gsi_cfg
from cs2bot.gsi.models import GameState
from cs2bot.gsi.recorder import StateRecorder
from cs2bot.gsi.server import GSIServer
from cs2bot.logging_setup import setup_logging
from cs2bot.safety import (
    SafetyError,
    assert_safe_environment,
    cs2_has_insecure_flag,
    is_cs2_running,
)

app = typer.Typer(
    add_completion=False,
    help="Agente de investigación para CS2 en un servidor local offline.",
)

logger = logging.getLogger(__name__)

GSI_IDLE_WARNING_SECONDS = 15.0
CONFIG_OPTION_HELP = "Ruta al archivo config.yaml."
GSI_CFG_DESTINATION_HINT = (
    "<Steam>/steamapps/common/Counter-Strike Global Offensive/game/csgo/cfg/"
)


def _load(config_path: Path) -> AppConfig:
    """Carga la configuración y sale con código 1 si es inválida."""
    try:
        return load_config(config_path)
    except ConfigError as exc:
        typer.secho(f"Error de configuración: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc


@app.command()
def check(
    config_path: Path = typer.Option(
        DEFAULT_CONFIG_PATH,
        "--config",
        "-c",
        help=CONFIG_OPTION_HELP,
    ),
) -> None:
    """Verifica el entorno y muestra un resumen del estado del experimento."""
    cfg = _load(config_path)

    running = is_cs2_running(cfg)
    insecure = cs2_has_insecure_flag(cfg)
    safety_error: SafetyError | None = None
    try:
        assert_safe_environment(cfg)
    except SafetyError as exc:
        safety_error = exc

    typer.echo(f"cs2bot v{__version__}")
    typer.echo(f"Python: {platform.python_version()}")
    typer.echo(f"CS2 corriendo ({cfg.game.process_name}): {'sí' if running else 'no'}")
    typer.echo(f"Flag -insecure: {'sí' if insecure else 'no'}")
    typer.echo(f"Configuración: {config_path}")
    typer.echo(f"Salida del experimento: {cfg.experiment.output_dir}")

    if safety_error is not None:
        typer.secho(f"FALLO DE SEGURIDAD: {safety_error}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)
    if not running:
        typer.secho(
            "Aviso: CS2 no está corriendo; iniciá el juego con -insecure antes de usar 'run'.",
            fg=typer.colors.YELLOW,
        )
    else:
        typer.secho("Entorno seguro.", fg=typer.colors.GREEN)


@app.command("agent-calibrate")
def agent_calibrate(
    config_path: Path = typer.Option(
        DEFAULT_CONFIG_PATH,
        "--config",
        "-c",
        help=CONFIG_OPTION_HELP,
    ),
    countdown: int = typer.Option(5, "--countdown", min=0, help="Segundos de cuenta atrás para enfocar CS2."),
    settle: float = typer.Option(0.4, "--settle", min=0.1, max=2.0, help="Segundos de espera tras mover el mouse."),
    output: Path | None = typer.Option(None, "--output", help="Ruta para calibration.json (por defecto runs/calibration.json)."),
    debug_dir: Path | None = typer.Option(None, "--debug-dir", help="Carpeta para frames de debug (por defecto runs/calibration_debug)."),
    wait_focus: bool = typer.Option(False, "--wait-focus", help="Esperar hasta 60s a que CS2 tenga el foco y contar 3s."),
) -> None:
    """Mide counts por píxel con correlación de fase."""
    cfg = _load(config_path)
    try:
        assert_safe_environment(cfg)
    except SafetyError as exc:
        typer.secho(f"FALLO DE SEGURIDAD: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    # emergency
    try:
        from cs2bot.control.emergency import EmergencyStop
    except Exception as exc:
        typer.secho(f"Error al cargar emergencia: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    try:
        emergency = EmergencyStop(cfg.input.emergency_key)
        emergency.start()
    except Exception as exc:
        typer.secho(f"Error emergencia: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    # capture y controller
    try:
        from cs2bot.capture.screen import ScreenCapture
        from cs2bot.control.controller import build_controller

        cap = ScreenCapture(cfg)
        controller = build_controller(cfg, dry_run=False, require_focus=False)
        # no necesitamos foco estricto para calibrar, pero sí CS2 al frente
    except Exception as exc:
        typer.secho(f"Error al inicializar captura/controller: {exc}", fg=typer.colors.RED, err=True)
        try:
            emergency.stop()
        except Exception:
            pass
        raise typer.Exit(code=1) from exc

    # calibrar con try/finally para soltar y volver
    try:
        from cs2bot.agent.calibration import run_calibration

        # usar controller interno, emergency ya activo
        # envolver controller para que emergency corte en cualquier momento
        with cap:
            with controller:
                # asegurar que controller emergency esté activo
                try:
                    controller._emergency.start()
                except Exception:
                    pass
                result = run_calibration(
                    capture=cap,
                    controller=controller,
                    emergency=emergency,
                    capture_w=cfg.capture.width,
                    capture_h=cfg.capture.height,
                    countdown_s=countdown,
                    settle_s=settle,
                    output_path=output,
                    debug_dir=debug_dir,
                    window_title=cfg.game.window_title,
                    wait_focus=wait_focus,
                )
                typer.echo(f"Calibración exitosa: x={result.counts_per_px_x:.4f} y={result.counts_per_px_y:.4f}")
    except RuntimeError as exc:
        typer.secho(f"Calibración abortada: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    except Exception as exc:
        typer.secho(f"Error inesperado: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    finally:
        try:
            controller.release_all()
        except Exception:
            pass
        try:
            emergency.stop()
        except Exception:
            pass
        try:
            cap.close()
        except Exception:
            pass


@app.command("run")
def run(
    config_path: Path = typer.Option(
        DEFAULT_CONFIG_PATH,
        "--config",
        "-c",
        help=CONFIG_OPTION_HELP,
    ),
    weights: Path = typer.Option(Path("models/v1.pt"), "--weights", help="Ruta a modelo YOLO."),
    seconds: float = typer.Option(120.0, "--seconds", min=0.0, help="Segundos a correr (0 = hasta F10)."),
    dry_run: bool = typer.Option(False, "--dry-run", help="No envía entrada, solo loguea."),
    no_fire: bool = typer.Option(False, "--no-fire", help="No dispara."),
    conf: float | None = typer.Option(None, "--conf", min=0.0, max=1.0, help="Override conf_acquire."),
    device: str = typer.Option("auto", "--device", help="Dispositivo: auto, cpu, 0."),
    save_dir: Path | None = typer.Option(None, "--save-dir", help="Guarda frames anotados (ENGAGE 40, PATROL 10)."),
    save_raw: Path | None = typer.Option(None, "--save-raw", help="Guarda frames raw cada 0.7s (ENGAGE/ACQUIRE/baja conf) + txt YOLO."),
) -> None:
    """Ejecuta el agente por reglas (Paso 7)."""
    cfg = _load(config_path)
    try:
        assert_safe_environment(cfg)
    except SafetyError as exc:
        typer.secho(f"FALLO DE SEGURIDAD: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    # calibración check
    from cs2bot.agent.calibration import resolve_counts_per_px
    cpx, cpy = resolve_counts_per_px(cfg.agent)
    if (cpx is None or cpy is None) and not dry_run:
        typer.secho(
            "Falta calibración: counts_per_px es null y no hay runs/calibration.json. Ejecutá: python -m cs2bot.main agent-calibrate",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)

    # emergency
    from cs2bot.control.emergency import EmergencyStop
    from cs2bot.control.controller import build_controller
    from cs2bot.capture.screen import ScreenCapture
    from cs2bot.vision.detector import UltralyticsBackend, Detector
    from cs2bot.gsi.server import GSIServer
    try:
        emergency = EmergencyStop(cfg.input.emergency_key)
        emergency.start()
    except Exception as exc:
        typer.secho(f"Error emergencia: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    # GSI
    gsi_server = None
    try:
        gsi_server = GSIServer(cfg)
        gsi_server.start()
        typer.echo(f"GSI escuchando en http://{cfg.gsi.host}:{gsi_server.port}")
    except Exception as exc:
        typer.secho(f"Error GSI: {exc}", fg=typer.colors.RED, err=True)
        try:
            emergency.stop()
        except Exception:
            pass
        raise typer.Exit(code=1) from exc

    # capture
    try:
        capture = ScreenCapture(cfg)
    except Exception as exc:
        typer.secho(f"Error captura: {exc}", fg=typer.colors.RED, err=True)
        try:
            gsi_server.stop()
        except Exception:
            pass
        try:
            emergency.stop()
        except Exception:
            pass
        raise typer.Exit(code=1) from exc

    # detector
    try:
        from cs2bot.main import _resolve_device as _res_dev
        resolved = _res_dev(device)
    except Exception:
        resolved = device
    try:
        backend = UltralyticsBackend(weights=str(weights), conf=conf or cfg.agent.conf_acquire, device=resolved, imgsz=cfg.agent.imgsz)
        detector = Detector(backend)
    except Exception as exc:
        typer.secho(f"Error detector: {exc}", fg=typer.colors.RED, err=True)
        try:
            capture.close()
        except Exception:
            pass
        try:
            gsi_server.stop()
        except Exception:
            pass
        try:
            emergency.stop()
        except Exception:
            pass
        raise typer.Exit(code=1) from exc

    # controller
    try:
        controller = build_controller(cfg, dry_run=dry_run, require_focus=True)
    except Exception as exc:
        typer.secho(f"Error controller: {exc}", fg=typer.colors.RED, err=True)
        try:
            capture.close()
        except Exception:
            pass
        try:
            gsi_server.stop()
        except Exception:
            pass
        try:
            emergency.stop()
        except Exception:
            pass
        raise typer.Exit(code=1) from exc

    # output dir
    from datetime import datetime
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = PROJECT_ROOT / cfg.experiment.output_dir / "agent" / stamp
    out_dir.mkdir(parents=True, exist_ok=True)

    # run loop con try/finally que suelta todo
    try:
        from cs2bot.agent.runner import run_agent_loop
        typer.echo(f"Agente corriendo {seconds}s (F10 para parar) {'dry-run' if dry_run else ''}...")
        run_agent_loop(
            cfg=cfg,
            capture=capture,
            detector=detector,
            controller=controller,
            gsi_server=gsi_server,
            output_dir=out_dir,
            weights_path=weights,
            seconds=seconds,
            dry_run=dry_run,
            no_fire=no_fire,
            conf_override=conf,
            save_dir=save_dir,
            save_raw_dir=save_raw,
            emergency=emergency,
        )
        typer.echo(f"Agente terminado. Log en {out_dir}")
    except KeyboardInterrupt:
        typer.echo("Interrumpido Ctrl+C")
    except Exception as exc:
        # PerceptionGuardError debe salir con código 2 y sin traceback
        try:
            from cs2bot.agent.runner import PerceptionGuardError
            if isinstance(exc, PerceptionGuardError):
                typer.echo(str(exc))
                raise typer.Exit(code=2)
        except typer.Exit:
            raise
        except Exception:
            pass
        typer.secho(f"Error en agente: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    finally:
        try:
            controller.release_all()
        except Exception:
            pass
        try:
            controller._emergency.stop()
        except Exception:
            pass
        try:
            capture.close()
        except Exception:
            pass
        try:
            gsi_server.stop()
        except Exception:
            pass
        try:
            emergency.stop()
        except Exception:
            pass


@app.command("experiment")
def experiment(
    name: str = typer.Option("exp", "--name", help="Nombre base del experimento"),
    episodes: int = typer.Option(3, "--episodes", min=1, help="Cantidad de episodios"),
    episode_seconds: float = typer.Option(60, "--episode-seconds", min=1, help="Segundos por episodio"),
    pause_seconds: float = typer.Option(5, "--pause-seconds", min=0, help="Pausa entre episodios (cuenta regresiva)"),
    weights: Path = typer.Option(Path("models/v1.pt"), "--weights", help="Ruta a modelo YOLO"),
    config_path: Path = typer.Option(DEFAULT_CONFIG_PATH, "--config", "-c", help=CONFIG_OPTION_HELP),
    device: str = typer.Option("auto", "--device", help="Dispositivo: auto, cpu, 0"),
    no_fire: bool = typer.Option(False, "--no-fire", help="No disparar"),
    dry_run: bool = typer.Option(False, "--dry-run", help="No envía entrada, solo loguea"),
    set_opt: list[str] = typer.Option(None, "--set", help="Override config clave=valor (repetible, ej. --set agent.aim_gain=0.5)"),
) -> None:
    """Corre N episodios seguidos en la misma partida y mide resultados."""
    # lógica en módulo nuevo para no agrandar main.py
    try:
        from cs2bot.experiment.runner import apply_set_overrides, run_experiment
    except Exception as exc:
        typer.secho(f"Error cargando experimento: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    cfg = _load(config_path)
    # aplicar overrides con validación
    if set_opt:
        try:
            cfg = apply_set_overrides(cfg, set_opt)
        except ValueError as exc:
            typer.secho(f"Error en --set: {exc}", fg=typer.colors.RED, err=True)
            raise typer.Exit(code=1) from exc

    try:
        assert_safe_environment(cfg)
    except SafetyError as exc:
        typer.secho(f"FALLO DE SEGURIDAD: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    # chequeo calibración
    from cs2bot.agent.calibration import resolve_counts_per_px
    cpx, cpy = resolve_counts_per_px(cfg.agent)
    if (cpx is None or cpy is None) and not dry_run:
        typer.secho("Falta calibración: counts_per_px null y no hay runs/calibration.json. Ejecutá agent-calibrate", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)

    # init heavy deps
    from cs2bot.control.emergency import EmergencyStop
    from cs2bot.control.controller import build_controller
    from cs2bot.capture.screen import ScreenCapture
    from cs2bot.vision.detector import UltralyticsBackend, Detector

    try:
        emergency = EmergencyStop(cfg.input.emergency_key)
        emergency.start()
    except Exception as exc:
        typer.secho(f"Error emergencia: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    gsi_server = None
    try:
        from cs2bot.gsi.server import GSIServer
        gsi_server = GSIServer(cfg)
        gsi_server.start()
        typer.echo(f"GSI escuchando en http://{cfg.gsi.host}:{gsi_server.port}")
    except Exception as exc:
        typer.secho(f"Error GSI: {exc}", fg=typer.colors.RED, err=True)
        try:
            emergency.stop()
        except Exception:
            pass
        raise typer.Exit(code=1) from exc

    try:
        capture = ScreenCapture(cfg)
    except Exception as exc:
        typer.secho(f"Error captura: {exc}", fg=typer.colors.RED, err=True)
        try:
            gsi_server.stop()
        except Exception:
            pass
        try:
            emergency.stop()
        except Exception:
            pass
        raise typer.Exit(code=1) from exc

    try:
        resolved = _resolve_device(device)
    except Exception:
        resolved = device
    try:
        backend = UltralyticsBackend(weights=str(weights), conf=cfg.agent.conf_acquire, device=resolved, imgsz=cfg.agent.imgsz)
        detector = Detector(backend)
    except Exception as exc:
        typer.secho(f"Error detector: {exc}", fg=typer.colors.RED, err=True)
        try:
            capture.close()
        except Exception:
            pass
        try:
            gsi_server.stop()
        except Exception:
            pass
        try:
            emergency.stop()
        except Exception:
            pass
        raise typer.Exit(code=1) from exc

    try:
        controller = build_controller(cfg, dry_run=dry_run, require_focus=True)
    except Exception as exc:
        typer.secho(f"Error controller: {exc}", fg=typer.colors.RED, err=True)
        try:
            capture.close()
        except Exception:
            pass
        try:
            gsi_server.stop()
        except Exception:
            pass
        try:
            emergency.stop()
        except Exception:
            pass
        raise typer.Exit(code=1) from exc

    output_base = PROJECT_ROOT / cfg.experiment.output_dir / "experiments"
    output_base.mkdir(parents=True, exist_ok=True)
    typer.echo(f"Experimento '{name}' {episodes}x{episode_seconds}s (pausa {pause_seconds}s) -> {output_base}")

    try:
        summary = run_experiment(
            cfg=cfg,
            capture=capture,
            detector=detector,
            controller=controller,
            gsi_server=gsi_server,
            output_base=output_base,
            name=name,
            episodes=episodes,
            episode_seconds=episode_seconds,
            pause_seconds=pause_seconds,
            weights_path=weights,
            emergency=emergency,
            no_fire=no_fire,
            dry_run=dry_run,
            set_overrides=set_opt,
            device=resolved,
        )
        exp_dir_name = f"{name}_{summary['meta']['timestamp']}" if "meta" in summary else name
        # buscar exp_dir real (el que creó run_experiment)
        # run_experiment ya creó carpeta, informamos
        typer.echo(f"Experimento terminado. Resumen en {output_base}/{exp_dir_name}")
        if not summary.get("meta", {}).get("completed", True):
            typer.secho("Experimento cortado por F10 (incompleto).", fg=typer.colors.YELLOW)
    except KeyboardInterrupt:
        typer.echo("Interrumpido Ctrl+C")
    except Exception as exc:
        try:
            from cs2bot.agent.runner import PerceptionGuardError
            if isinstance(exc, PerceptionGuardError):
                typer.echo(str(exc))
                raise typer.Exit(code=2)
        except typer.Exit:
            raise
        except Exception:
            pass
        typer.secho(f"Error en experimento: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    finally:
        try:
            controller.release_all()
        except Exception:
            pass
        try:
            controller._emergency.stop()
        except Exception:
            pass
        try:
            capture.close()
        except Exception:
            pass
        try:
            gsi_server.stop()
        except Exception:
            pass
        try:
            emergency.stop()
        except Exception:
            pass



@app.command("experiment-sweep")
def experiment_sweep(
    param: str = typer.Option(..., "--param", help="Parámetro a variar (ej. agent.aim_gain)"),
    values: str = typer.Option(..., "--values", help="Valores separados por coma (ej. 0.5,0.7,0.9)"),
    episodes: int = typer.Option(3, "--episodes", min=1, help="Episodios por valor"),
    episode_seconds: float = typer.Option(60, "--episode-seconds", min=1, help="Segundos por episodio"),
    weights: Path = typer.Option(Path("models/v1.pt"), "--weights", help="Ruta a modelo YOLO"),
    config_path: Path = typer.Option(DEFAULT_CONFIG_PATH, "--config", "-c", help=CONFIG_OPTION_HELP),
    device: str = typer.Option("auto", "--device", help="Dispositivo"),
    no_fire: bool = typer.Option(False, "--no-fire", help="No disparar"),
    name: str = typer.Option("sweep", "--name", help="Nombre base sweep"),
) -> None:
    """Sweep paramétrico secuencial reutilizando experiment."""
    try:
        from cs2bot.experiment.sweep import run_sweep
        from cs2bot.experiment.runner import apply_set_overrides
    except Exception as exc:
        typer.secho(f"Error cargando sweep: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    cfg = _load(config_path)
    try:
        assert_safe_environment(cfg)
    except Exception as exc:
        typer.secho(f"FALLO: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    from cs2bot.agent.calibration import resolve_counts_per_px
    cpx, cpy = resolve_counts_per_px(cfg.agent)
    if (cpx is None or cpy is None) and True:  # allow dry?
        pass
    # parse values
    vals = [v.strip() for v in values.split(",") if v.strip()!=""]
    if not vals:
        typer.secho("No hay valores en --values", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)
    # init deps
    from cs2bot.control.emergency import EmergencyStop
    from cs2bot.control.controller import build_controller
    from cs2bot.capture.screen import ScreenCapture
    from cs2bot.vision.detector import UltralyticsBackend, Detector
    try:
        emergency = EmergencyStop(cfg.input.emergency_key)
        emergency.start()
    except Exception as exc:
        typer.secho(f"Error emergencia: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    gsi_server=None
    try:
        from cs2bot.gsi.server import GSIServer
        gsi_server=GSIServer(cfg)
        gsi_server.start()
        typer.echo(f"GSI escuchando en http://{cfg.gsi.host}:{gsi_server.port}")
    except Exception as exc:
        typer.secho(f"Error GSI: {exc}", fg=typer.colors.RED, err=True)
        try:
            emergency.stop()
        except Exception:
            pass
        raise typer.Exit(code=1) from exc
    try:
        capture=ScreenCapture(cfg)
    except Exception as exc:
        typer.secho(f"Error captura: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    try:
        from cs2bot.main import _resolve_device as _res
        resolved=_res(device)
    except Exception:
        resolved=device
    try:
        backend=UltralyticsBackend(weights=str(weights), conf=cfg.agent.conf_acquire, device=resolved, imgsz=cfg.agent.imgsz)
        detector=Detector(backend)
    except Exception as exc:
        typer.secho(f"Error detector: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    try:
        controller=build_controller(cfg, dry_run=False, require_focus=True)
    except Exception as exc:
        typer.secho(f"Error controller: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    from cs2bot.config import PROJECT_ROOT
    output_base=PROJECT_ROOT / cfg.experiment.output_dir / "experiments"
    output_base.mkdir(parents=True, exist_ok=True)
    typer.echo(f"Sweep {param} valores {vals} {episodes}x{episode_seconds}s -> {output_base}")
    try:
        sweep_dir=run_sweep(cfg=cfg, capture=capture, detector=detector, controller=controller, gsi_server=gsi_server, output_base=output_base, name=name, param=param, values=vals, episodes=episodes, episode_seconds=episode_seconds, weights_path=weights, emergency=emergency, no_fire=no_fire, device=resolved)
        typer.echo(f"Sweep terminado. Tabla en {sweep_dir/'sweep.md'}")
        if emergency and getattr(emergency, "triggered", False):
            typer.secho("Sweep cortado por F10", fg=typer.colors.YELLOW)
    except KeyboardInterrupt:
        typer.echo("Interrumpido")
    except Exception as exc:
        typer.secho(f"Error sweep: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    finally:
        try:
            controller.release_all()
        except Exception:
            pass
        try:
            controller._emergency.stop()
        except Exception:
            pass
        try:
            capture.close()
        except Exception:
            pass
        try:
            gsi_server.stop()
        except Exception:
            pass
        try:
            emergency.stop()
        except Exception:
            pass
@app.command("experiment-compare")
def experiment_compare(
    run_a: Path = typer.Argument(..., help="Carpeta experimento A (runs/experiments/... )"),
    run_b: Path = typer.Argument(..., help="Carpeta experimento B"),
    output: Path | None = typer.Option(None, "--output", "-o", help="Archivo markdown de salida (default stdout)"),
) -> None:
    """Compara dos experimentos y escribe tabla markdown."""
    try:
        from cs2bot.experiment.report import compare_summaries
    except Exception as exc:
        typer.secho(f"Error cargando compare: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    if not Path(run_a).exists():
        typer.secho(f"No existe {run_a}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)
    if not Path(run_b).exists():
        typer.secho(f"No existe {run_b}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)
    md = compare_summaries(Path(run_a), Path(run_b))
    if output:
        try:
            Path(output).write_text(md, encoding="utf-8")
            typer.echo(f"Comparación escrita en {output}")
        except Exception as exc:
            typer.secho(f"Error escribiendo {output}: {exc}", fg=typer.colors.RED, err=True)
            raise typer.Exit(code=1) from exc
    typer.echo(md)


@app.command("gsi-cfg")
def gsi_cfg(
    config_path: Path = typer.Option(
        DEFAULT_CONFIG_PATH,
        "--config",
        "-c",
        help=CONFIG_OPTION_HELP,
    ),
    out_dir: Path | None = typer.Option(
        None,
        "--out-dir",
        help="Carpeta donde generar el .cfg (por defecto, experiment.output_dir).",
    ),
) -> None:
    """Genera el archivo .cfg de GSI para copiarlo manualmente a CS2."""
    cfg = _load(config_path)

    try:
        cfg_path = write_gsi_cfg(cfg, out_dir)
    except (ValueError, OSError) as exc:
        typer.secho(f"No se pudo generar el .cfg: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(f"Archivo generado: {cfg_path}")
    typer.echo(f"URI de GSI: http://{cfg.gsi.host}:{cfg.gsi.port}")
    typer.echo("")
    typer.echo("Pasos para activarlo:")
    typer.echo(f"  1. Copiá {GSI_CFG_FILENAME} a:")
    typer.echo(f"     {GSI_CFG_DESTINATION_HINT}")
    typer.echo("     (en CS2 la carpeta sigue llamándose 'csgo').")
    typer.echo("  2. Reiniciá CS2 (el .cfg se lee solo al arrancar).")
    typer.echo("  3. Verificá con: python -m cs2bot.main gsi-listen")
    typer.secho(
        "Importante: cs2bot nunca escribe en la carpeta del juego; "
        "la copia del archivo es manual.",
        fg=typer.colors.YELLOW,
    )


@app.command("gsi-probe")
def gsi_probe(
    config_path: Path = typer.Option(DEFAULT_CONFIG_PATH, "--config", "-c", help=CONFIG_OPTION_HELP),
    seconds: float = typer.Option(10.0, "--seconds", min=1.0, help="Duración."),
) -> None:
    """Durante 10s indica si llegan position y forward."""
    cfg = _load(config_path)
    from cs2bot.gsi.server import GSIServer

    typer.echo(f"Probando GSI {seconds}s en http://{cfg.gsi.host}:{cfg.gsi.port} — verificá que el .cfg nuevo (con player_position) esté copiado en game/csgo/cfg")
    seen_pos = 0
    seen_fwd = 0
    total = 0

    def _on_state(st: GameState):
        nonlocal seen_pos, seen_fwd, total
        total += 1
        if st.player and st.player.position:
            seen_pos += 1
        if st.player and st.player.forward:
            seen_fwd += 1
        pos = st.player.position if st.player else None
        fwd = st.player.forward if st.player else None
        yaw = st.player.yaw_deg if st.player else None
        typer.echo(f"#{total} pos={pos} fwd={fwd} yaw={yaw}")

    try:
        with GSIServer(cfg, on_state=_on_state) as srv:
            typer.echo(f"Escuchando... (port {srv.port})")
            import time as _t

            _t.sleep(seconds)
    except OSError as e:
        typer.secho(f"Puerto en uso o error: {e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from e
    typer.echo(f"Resultado: {total} mensajes, {seen_pos} con position, {seen_fwd} con forward")
    if seen_pos == 0 or seen_fwd == 0:
        typer.secho("No llegan position/forward → recopiá gamestate_integration_cs2bot.cfg al juego y reiniciá mapa. Degrada a modo sin posición.", fg=typer.colors.YELLOW)
    else:
        typer.secho("OK: llegan position y forward", fg=typer.colors.GREEN)


def _format_state(state: GameState) -> str:
    """Resume un GameState en una sola línea legible."""
    map_name = state.map.name if state.map is not None else None
    head = f"[{map_name or 'mapa ?'}]"

    round_number = state.map.round if state.map is not None else None
    phase = state.round.phase if state.round is not None else None
    if round_number is not None:
        head += f" ronda {round_number}"
    elif phase is not None:
        head += f" fase {phase}"
    else:
        head += " ronda ?"

    parts: list[str] = [head]

    ct = state.map.team_ct.score if state.map is not None and state.map.team_ct else None
    t = state.map.team_t.score if state.map is not None and state.map.team_t else None
    if ct is not None or t is not None:
        parts.append(f"CT {ct if ct is not None else '?'}-{t if t is not None else '?'} T")

    player_state = state.player.state if state.player is not None else None
    if player_state is not None:
        if player_state.health is not None:
            parts.append(f"HP {player_state.health}")
        if player_state.armor is not None:
            parts.append(f"armor {player_state.armor}")

    weapon = state.active_weapon
    if weapon is not None and weapon.name is not None:
        # GSI usa nombres tipo "weapon_ak47"; en la línea mostramos "ak47".
        display_name = weapon.name.removeprefix("weapon_")
        weapon_text = f"arma {display_name}"
        if weapon.ammo_clip is not None:
            reserve = weapon.ammo_reserve if weapon.ammo_reserve is not None else "?"
            weapon_text += f" {weapon.ammo_clip}/{reserve}"
        parts.append(weapon_text)

    match_stats = state.player.match_stats if state.player is not None else {}
    kills = match_stats.get("kills")
    deaths = match_stats.get("deaths")
    if kills is not None or deaths is not None:
        parts.append(
            f"kills {kills if kills is not None else '?'} "
            f"deaths {deaths if deaths is not None else '?'}"
        )

    return " | ".join(parts)


@app.command("gsi-listen")
def gsi_listen(
    config_path: Path = typer.Option(
        DEFAULT_CONFIG_PATH,
        "--config",
        "-c",
        help=CONFIG_OPTION_HELP,
    ),
    seconds: float | None = typer.Option(
        None,
        "--seconds",
        "-s",
        min=0.0,
        help="Duración máxima en segundos (por defecto, hasta Ctrl+C).",
    ),
    record: bool = typer.Option(
        True,
        "--record/--no-record",
        help="Guardar los estados en runs/<fecha>/gsi.jsonl.",
    ),
) -> None:
    """Escucha estados de GSI, imprime uno por línea y opcionalmente los graba."""
    cfg = _load(config_path)

    try:
        assert_safe_environment(cfg)
    except SafetyError as exc:
        typer.secho(f"FALLO DE SEGURIDAD: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    stop_event = threading.Event()

    def _handle_sigint(signum: int, frame: object) -> None:
        stop_event.set()

    previous_handler = signal.signal(signal.SIGINT, _handle_sigint)

    output_dir = PROJECT_ROOT / cfg.experiment.output_dir
    recorder = StateRecorder(output_dir) if record else None
    if recorder is not None:
        typer.echo(f"Grabando estados en: {recorder.path}")

    received = 0
    received_lock = threading.Lock()

    def _on_state(state: GameState) -> None:
        nonlocal received
        with received_lock:
            received += 1
        typer.echo(_format_state(state))
        if recorder is not None:
            recorder.record(state)

    try:
        with GSIServer(cfg, on_state=_on_state) as server:
            typer.echo(f"Escuchando GSI en http://{cfg.gsi.host}:{server.port}")
            typer.echo("Ctrl+C para terminar. Esperando estados...")

            deadline = None if seconds is None else time.monotonic() + seconds
            next_idle_warning = time.monotonic() + GSI_IDLE_WARNING_SECONDS

            while not stop_event.is_set():
                if deadline is not None and time.monotonic() >= deadline:
                    break
                wait_step = 0.2 if deadline is None else min(0.2, deadline - time.monotonic())
                stop_event.wait(timeout=max(wait_step, 0.0))

                now = time.monotonic()
                if now >= next_idle_warning:
                    next_idle_warning = now + GSI_IDLE_WARNING_SECONDS
                    if server.latest() is None:
                        typer.secho(
                            "Aún no llegaron estados de GSI. Revisá: el .cfg copiado en "
                            "game/csgo/cfg, que el token coincida y que CS2 esté en partida.",
                            fg=typer.colors.YELLOW,
                        )
    except OSError as exc:
        typer.secho(f"No se pudo iniciar el servidor GSI: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    finally:
        signal.signal(signal.SIGINT, previous_handler)
        if recorder is not None:
            recorder.close()

    with received_lock:
        total = received
    typer.echo(f"Fin: {total} estado(s) recibido(s).")


def _percentile(data: list[float], p: float) -> float:
    """Percentil p (0-100) sin numpy."""
    if not data:
        return 0.0
    sorted_data = sorted(data)
    k = (len(sorted_data) - 1) * (p / 100)
    f = int(k)
    c = min(f + 1, len(sorted_data) - 1)
    if f == c:
        return float(sorted_data[f])
    d0 = sorted_data[f] * (c - k)
    d1 = sorted_data[c] * (k - f)
    return float(d0 + d1)


@app.command("capture-bench")
def capture_bench(
    config_path: Path = typer.Option(
        DEFAULT_CONFIG_PATH,
        "--config",
        "-c",
        help=CONFIG_OPTION_HELP,
    ),
    seconds: float = typer.Option(
        10.0,
        "--seconds",
        "-s",
        min=0.0,
        help="Duración en segundos.",
    ),
    save_last: Path | None = typer.Option(
        None,
        "--save-last",
        help="Ruta donde guardar el último frame como PNG.",
    ),
) -> None:
    """Mide el rendimiento de la captura de pantalla."""
    cfg = _load(config_path)

    try:
        assert_safe_environment(cfg)
    except SafetyError as exc:
        typer.secho(f"FALLO DE SEGURIDAD: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    try:
        from cs2bot.capture.fps import FPSMeter, FrameLimiter
        from cs2bot.capture.screen import CaptureError, ScreenCapture
    except Exception as exc:
        typer.secho(f"Error al cargar el módulo de captura: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    import cv2  # type: ignore[import-untyped]

    try:
        with ScreenCapture(cfg) as cap:
            try:
                mon_w, mon_h = cap.monitor_size
            except Exception as exc:
                typer.secho(f"Error de captura: {exc}", fg=typer.colors.RED, err=True)
                raise typer.Exit(code=1) from exc

            typer.echo(f"Monitor: {mon_w}x{mon_h} -> salida {cfg.capture.width}x{cfg.capture.height} @ {cfg.capture.target_fps} FPS")
            typer.echo(f"Midiendo durante {seconds:.1f}s...")

            limiter = FrameLimiter(float(cfg.capture.target_fps))
            fps_meter = FPSMeter(window=60)

            grab_times: list[float] = []
            fps_samples: list[float] = []
            total_frames = 0
            last_frame = None

            start = time.perf_counter()
            last_print = start
            deadline = start + float(seconds)

            interrupted = False
            try:
                while time.perf_counter() < deadline:
                    t0 = time.perf_counter()
                    try:
                        frame = cap.grab()
                    except Exception as exc:
                        typer.secho(f"Error de captura: {exc}", fg=typer.colors.RED, err=True)
                        raise typer.Exit(code=1) from exc
                    t1 = time.perf_counter()
                    grab_times.append((t1 - t0) * 1000.0)
                    last_frame = frame
                    fps_meter.tick()
                    total_frames += 1

                    now = time.perf_counter()
                    if now - last_print >= 1.0:
                        fps = fps_meter.fps
                        fps_samples.append(fps)
                        typer.echo(f"[{now - start:5.1f}s] FPS: {fps:.1f}  frames: {total_frames}")
                        last_print = now

                    limiter.wait()
            except KeyboardInterrupt:
                interrupted = True
                typer.echo("\nInterrumpido por el usuario (Ctrl+C).")

            elapsed = time.perf_counter() - start
            if elapsed <= 0:
                elapsed = 1e-6

            avg_fps = total_frames / elapsed if elapsed > 0 else 0.0
            if fps_samples:
                fps_min = min(fps_samples)
                fps_max = max(fps_samples)
            else:
                fps_val = fps_meter.fps
                fps_min = fps_max = fps_val

            grab_mean = sum(grab_times) / len(grab_times) if grab_times else 0.0
            grab_p95 = _percentile(grab_times, 95) if grab_times else 0.0

            typer.echo("")
            typer.echo("--- Resultados capture-bench ---")
            typer.echo(f"Frames totales: {total_frames}")
            typer.echo(f"Tiempo total: {elapsed:.2f} s")
            typer.echo(f"FPS promedio: {avg_fps:.1f}")
            typer.echo(f"FPS ventana min/max: {fps_min:.1f} / {fps_max:.1f}")
            typer.echo(f"Grab tiempo medio: {grab_mean:.2f} ms")
            typer.echo(f"Grab p95: {grab_p95:.2f} ms")
            typer.echo(f"Monitor: {mon_w}x{mon_h}")
            typer.echo(f"Salida: {cfg.capture.width}x{cfg.capture.height}")
            typer.echo(f"Target FPS: {cfg.capture.target_fps}")

            if interrupted:
                typer.echo("Benchmark interrumpido.")

            if save_last is not None and last_frame is not None:
                try:
                    save_last.parent.mkdir(parents=True, exist_ok=True)
                    ok = cv2.imwrite(str(save_last), last_frame)
                    if ok:
                        typer.echo(f"Último frame guardado en: {save_last}")
                    else:
                        typer.secho(f"No se pudo guardar {save_last}", fg=typer.colors.RED, err=True)
                except Exception as exc:
                    typer.secho(f"Error al guardar {save_last}: {exc}", fg=typer.colors.RED, err=True)

    except typer.Exit:
        raise
    except Exception as exc:
        typer.secho(f"Error de captura: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc


@app.command("capture-snap")
def capture_snap(
    config_path: Path = typer.Option(
        DEFAULT_CONFIG_PATH,
        "--config",
        "-c",
        help=CONFIG_OPTION_HELP,
    ),
    count: int = typer.Option(
        1,
        "--count",
        min=1,
        help="Cantidad de capturas.",
    ),
    interval: float = typer.Option(
        1.0,
        "--interval",
        min=0.0,
        help="Intervalo entre capturas en segundos.",
    ),
    out_dir: Path | None = typer.Option(
        None,
        "--out-dir",
        help="Carpeta de salida (por defecto data/frames/<timestamp>/).",
    ),
) -> None:
    """Guarda capturas PNG numeradas para el dataset."""
    cfg = _load(config_path)

    try:
        assert_safe_environment(cfg)
    except SafetyError as exc:
        typer.secho(f"FALLO DE SEGURIDAD: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    try:
        from cs2bot.capture.screen import CaptureError, ScreenCapture
    except Exception as exc:
        typer.secho(f"Error al cargar el módulo de captura: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    import cv2  # type: ignore[import-untyped]

    if out_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        target_dir = PROJECT_ROOT / "data" / "frames" / stamp
    else:
        target_dir = Path(out_dir)

    try:
        target_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        typer.secho(f"No se pudo crear {target_dir}: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(f"Guardando {count} captura(s) en: {target_dir}")

    try:
        with ScreenCapture(cfg) as cap:
            for i in range(count):
                try:
                    frame = cap.grab()
                except Exception as exc:
                    typer.secho(f"Error de captura: {exc}", fg=typer.colors.RED, err=True)
                    raise typer.Exit(code=1) from exc

                path = target_dir / f"frame_{i+1:06d}.png"
                try:
                    ok = cv2.imwrite(str(path), frame)
                    if not ok:
                        typer.secho(f"No se pudo guardar {path}", fg=typer.colors.RED, err=True)
                        raise typer.Exit(code=1)
                except Exception as exc:
                    typer.secho(f"Error al guardar {path}: {exc}", fg=typer.colors.RED, err=True)
                    raise typer.Exit(code=1) from exc

                typer.echo(f"Guardado {path} ({cfg.capture.width}x{cfg.capture.height})")

                if interval > 0 and i < count - 1:
                    try:
                        time.sleep(interval)
                    except KeyboardInterrupt:
                        typer.echo("\nInterrumpido por el usuario (Ctrl+C).")
                        break
    except KeyboardInterrupt:
        typer.echo("\nInterrumpido por el usuario (Ctrl+C).")
    except typer.Exit:
        raise
    except Exception as exc:
        typer.secho(f"Error de captura: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    typer.echo("Listo.")


@app.command("input-emergency-test")
def input_emergency_test(
    config_path: Path = typer.Option(
        DEFAULT_CONFIG_PATH,
        "--config",
        "-c",
        help=CONFIG_OPTION_HELP,
    ),
    seconds: float = typer.Option(
        30.0,
        "--seconds",
        "-s",
        min=0.0,
        help="Segundos a esperar la tecla de emergencia.",
    ),
) -> None:
    """Prueba solo la tecla de emergencia (no envía entrada)."""
    cfg = _load(config_path)

    try:
        assert_safe_environment(cfg)
    except SafetyError as exc:
        typer.secho(f"FALLO DE SEGURIDAD: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    try:
        from cs2bot.control.emergency import EmergencyStop
        from cs2bot.control.errors import InputError
    except Exception as exc:
        typer.secho(f"Error al cargar el módulo de control: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    key_name = cfg.input.emergency_key
    try:
        emergency = EmergencyStop(key_name)
    except InputError as exc:
        typer.secho(f"Error de emergencia: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(f"Presioná {key_name} para probar la tecla de emergencia")
    typer.echo(f"Esperando {seconds:.0f}s... (Ctrl+C para cancelar)")

    try:
        with emergency:
            triggered = emergency.wait(timeout=float(seconds))
            if triggered:
                typer.secho(
                    f"¡Emergencia detectada! Tecla {key_name} funciona.",
                    fg=typer.colors.GREEN,
                )
                typer.echo("Soltando todo y saliendo.")
            else:
                typer.echo(
                    f"No se detectó la tecla en {seconds:.0f}s. "
                    f"Verificá config input.emergency_key ({key_name})."
                )
    except KeyboardInterrupt:
        typer.echo("\nInterrumpido por el usuario (Ctrl+C).")
    except InputError as exc:
        typer.secho(f"Error de emergencia: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc


@app.command("input-test")
def input_test(
    config_path: Path = typer.Option(
        DEFAULT_CONFIG_PATH,
        "--config",
        "-c",
        help=CONFIG_OPTION_HELP,
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="No envía entrada real, solo imprime eventos simulados.",
    ),
    countdown: int = typer.Option(
        5,
        "--countdown",
        min=0,
        help="Segundos de cuenta regresiva para enfocar la ventana.",
    ),
    allow_any_window: bool = typer.Option(
        False,
        "--allow-any-window",
        help="Permitir cualquier ventana enfocada (solo para probar en Bloc de notas).",
    ),
    mouse_px: int = typer.Option(
        60,
        "--mouse-px",
        min=1,
        max=1500,
        help="Distancia del movimiento de mouse en los pasos 2 y 3 (1..1500).",
    ),
    hold: float = typer.Option(
        0.3,
        "--hold",
        min=0.05,
        max=3.0,
        help="Duracion de las teclas mantenidas (w y ctrl) en segundos (0.05..3.0).",
    ),
    only: str = typer.Option(
        "all",
        "--only",
        help="Ejecuta solo ese paso: all, walk, mouse, jump, crouch, click.",
        case_sensitive=False,
    ),
    mouse_return: bool = typer.Option(
        True,
        "--mouse-return/--no-mouse-return",
        help="Si --no-mouse-return, el paso de volver a la izquierda no se ejecuta.",
    ),
    crouch_key: str | None = typer.Option(
        None,
        "--crouch-key",
        help="Tecla para agacharse (default: config keys.crouch).",
    ),
) -> None:
    """Secuencia corta de entrada para validar el controlador."""
    # Validacion de --only con salida clara y exit code 2
    valid_only = {"all", "walk", "mouse", "jump", "crouch", "click"}
    if only.lower() not in valid_only:
        typer.secho(
            f"Valor invalido para --only: '{only}'. Validos: {', '.join(sorted(valid_only))}",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=2)
    cfg = _load(config_path)

    # Resolver tecla de agacharse: CLI override o config
    effective_crouch = crouch_key if crouch_key is not None else cfg.keys.crouch
    try:
        from cs2bot.control.keys import SCANCODES, resolve_scancode

        key_norm = effective_crouch.strip().lower()
        if key_norm not in SCANCODES:
            raise ValueError
        resolve_scancode(effective_crouch)
    except Exception:
        from cs2bot.control.keys import SCANCODES

        valid = ", ".join(sorted(SCANCODES))
        typer.secho(
            f"Tecla invalida para --crouch-key: '{effective_crouch}'. Validas: {valid}",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=2)

    try:
        assert_safe_environment(cfg)
    except SafetyError as exc:
        typer.secho(f"FALLO DE SEGURIDAD: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    if allow_any_window:
        typer.secho(
            "Advertencia: --allow-any-window activo, solo para probar en el Bloc de notas. "
            "No usar en partida real.",
            fg=typer.colors.YELLOW,
        )

    if countdown > 0:
        if allow_any_window:
            typer.echo(f"Enfocá la ventana donde querés probar (ej. Bloc de notas) en {countdown}s...")
        else:
            typer.echo(f"Enfocá la ventana '{cfg.game.window_title}' en {countdown}s...")
        for i in range(countdown, 0, -1):
            typer.echo(f"  {i}...")
            try:
                time.sleep(1)
            except KeyboardInterrupt:
                typer.echo("\nInterrumpido por el usuario (Ctrl+C).")
                raise typer.Exit(code=0) from None
        typer.echo("¡Iniciando secuencia!")

    try:
        from cs2bot.control.controller import build_controller
        from cs2bot.control.errors import EmergencyStopError, InputError, WindowNotFocusedError
    except Exception as exc:
        typer.secho(f"Error al cargar el módulo de control: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    try:
        controller = build_controller(cfg, dry_run=dry_run, require_focus=not allow_any_window)
    except InputError as exc:
        typer.secho(f"Error de entrada: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    except SafetyError as exc:
        typer.secho(f"FALLO DE SEGURIDAD: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    except Exception as exc:
        typer.secho(f"Error al inicializar el controlador: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    if dry_run:
        typer.echo("Modo dry-run: no se enviará entrada real.")

    only_norm = only.lower()

    def _move_total(ctrl, total_px: int):  # type: ignore[no-untyped-def]
        from cs2bot.control.controller import MAX_MOUSE_STEP

        remaining = total_px
        while remaining != 0:
            step = max(-MAX_MOUSE_STEP, min(MAX_MOUSE_STEP, remaining))
            ctrl.mouse_move(step, 0)
            try:
                ctrl.pause(0.02)
            except EmergencyStopError:
                raise
            remaining -= step

    _steps: list[tuple[str, callable, str]] = []
    if only_norm in ("all", "walk"):
        _steps.append((f"caminar adelante {hold:g}s (w)", lambda c, h=hold: c.hold("w", h), "w hecho"))
    if only_norm in ("all", "mouse"):
        _steps.append(
            (f"mover mouse {mouse_px}px derecha en pasos", lambda c, px=mouse_px: _move_total(c, px), f"{mouse_px}px derecha")
        )
        if mouse_return:
            _steps.append(
                (f"mover mouse {mouse_px}px izquierda en pasos", lambda c, px=mouse_px: _move_total(c, -px), f"{mouse_px}px izquierda")
            )
    if only_norm in ("all", "jump"):
        _steps.append(("salto (space)", lambda c: c.tap("space", 0.05), "salto hecho"))
    if only_norm in ("all", "crouch"):
        _steps.append((f"agacharse {hold:g}s ({effective_crouch})", lambda c, h=hold, ck=effective_crouch: c.hold(ck, h), "agachado"))
    if only_norm in ("all", "click"):
        _steps.append(("click izquierdo", lambda c: c.click("left", 0.05), "click hecho"))

    def _run_sequence(ctrl):  # type: ignore[no-untyped-def]
        total = len(_steps)
        for idx, (title, action, done_msg) in enumerate(_steps, start=1):
            typer.echo(f"{idx}/{total}: {title}...")
            action(ctrl)
            typer.echo(f"   -> {done_msg}")

    try:
        with controller:
            try:
                controller._emergency.start()
            except Exception as exc:
                typer.secho(f"Error de emergencia: {exc}", fg=typer.colors.RED, err=True)
                raise typer.Exit(code=1) from exc
            _run_sequence(controller)
            if dry_run:
                try:
                    events = controller._backend.events  # type: ignore[attr-defined]
                    typer.echo("Eventos simulados:")
                    for ev in events:
                        typer.echo(f"  {ev}")
                except Exception:
                    pass
            typer.secho("Secuencia completada.", fg=typer.colors.GREEN)
    except EmergencyStopError as exc:
        typer.secho(f"EMERGENCIA: {exc}", fg=typer.colors.RED, err=True)
        typer.echo("Teclas soltadas, saliendo.")
        raise typer.Exit(code=2) from exc
    except WindowNotFocusedError as exc:
        typer.secho(f"Ventana no enfocada: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    except InputError as exc:
        typer.secho(f"Error de entrada: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    except KeyboardInterrupt:
        typer.echo("\nInterrumpido por el usuario (Ctrl+C).")
        try:
            controller.release_all()
        except Exception:
            pass
    except Exception as exc:
        logger.exception("Error inesperado en input-test")
        typer.secho(f"Error inesperado: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc


@app.command("match-cfg")
def match_cfg(
    config_path: Path = typer.Option(
        DEFAULT_CONFIG_PATH,
        "--config",
        "-c",
        help=CONFIG_OPTION_HELP,
    ),
    preset: str = typer.Option(
        "dm",
        "--preset",
        help="Preset: dm, comp o duel.",
    ),
    map_name: str | None = typer.Option(
        None,
        "--map",
        help="Mapa (ej. de_dust2).",
    ),
    bots: int | None = typer.Option(
        None,
        "--bots",
        min=1,
        max=20,
        help="Cantidad de bots (1-20).",
    ),
    difficulty: int | None = typer.Option(
        None,
        "--difficulty",
        min=0,
        max=3,
        help="Dificultad de bots (0-3).",
    ),
    cheats: bool = typer.Option(
        False,
        "--cheats",
        help="Activar sv_cheats y cvars de prueba.",
    ),
    freezetime: int | None = typer.Option(
        None,
        "--freezetime",
        min=0,
        help="Segundos de freezetime (>=0).",
    ),
    roundtime: int | None = typer.Option(
        None,
        "--roundtime",
        min=1,
        max=60,
        help="Minutos de roundtime (1-60).",
    ),
    warmup: bool = typer.Option(
        False,
        "--warmup",
        help="Activar warmup (30s).",
    ),
    out_dir: Path | None = typer.Option(
        None,
        "--out-dir",
        help="Carpeta de salida (por defecto <experiment.output_dir>/match).",
    ),
    deploy: bool = typer.Option(
        False,
        "--deploy",
        help="Copiar los .cfg generados a game/csgo/cfg (resolviendo ruta Steam desde config).",
    ),
) -> None:
    """Genera cs2bot_pre.cfg y cs2bot_match.cfg para partida contra bots."""
    cfg = _load(config_path)

    # Validar preset manualmente para mensaje claro (typer no valida Literal)
    if preset not in ("dm", "comp", "duel"):
        typer.secho(
            f"Preset inválido '{preset}'. Válidos: dm, comp, duel",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)

    try:
        from cs2bot.match.cfg import render_launch_options, write_match_cfgs
        from cs2bot.match.settings import build_settings
    except Exception as exc:
        typer.secho(f"Error al cargar el módulo de partida: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    try:
        settings = build_settings(
            preset,
            map_name=map_name,
            bots=bots,
            difficulty=difficulty,
            cheats=cheats if cheats else None,
            freezetime=freezetime,
            roundtime_minutes=roundtime,
            warmup=warmup if warmup else None,
        )
    except Exception as exc:
        typer.secho(f"Error de configuración de partida: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    try:
        pre_path, match_path = write_match_cfgs(settings, output_dir=out_dir)
    except ValueError as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    except OSError as exc:
        typer.secho(f"No se pudo escribir los cfg: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    if deploy:
        try:
            from cs2bot.match.cfg import deploy_match_cfgs_to_game
            dest_pre, dest_match = deploy_match_cfgs_to_game(pre_path, match_path, cfg)
            typer.echo(f"Copiados a juego: {dest_pre} , {dest_match}")
        except FileNotFoundError as exc:
            typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
            raise typer.Exit(code=1) from exc
        except OSError as exc:
            typer.secho(f"No se pudo copiar a juego: {exc}", fg=typer.colors.RED, err=True)
            raise typer.Exit(code=1) from exc

    launch_opts = render_launch_options(cfg)

    typer.echo(f"Preset: {preset}  mapa: {settings.map_name}  bots: {settings.bots}  dificultad: {settings.difficulty}")
    typer.echo(f"Archivos generados:")
    typer.echo(f"  - {pre_path}")
    typer.echo(f"  - {match_path}")
    typer.echo("")
    if deploy:
        typer.echo("Con --deploy: copiados automáticamente a game/csgo/cfg (única escritura permitida en carpeta del juego).")
    else:
        typer.echo("Sin --deploy: copiá a mano ambos .cfg a:")
        typer.echo("     <Steam>/steamapps/common/Counter-Strike Global Offensive/game/csgo/cfg/")
        typer.echo("     (en CS2 la carpeta sigue llamándose 'csgo').")
        typer.echo("     Con --deploy se copian automáticamente a game/csgo/cfg (única escritura permitida).")
    typer.echo("  Lanzá CS2 con:")
    typer.echo(f"     {launch_opts}")
    typer.echo("     (siempre incluye -insecure y -condebug para console.log; el juego debe ocupar todo el monitor porque la captura toma el monitor completo)")
    typer.echo("  En la consola del menú principal (~), ejecutá:")
    typer.echo(f"     exec cs2bot_pre")
    typer.echo(f"     map {settings.map_name}")
    typer.echo("  Al cargar el mapa, en la consola ejecutá:")
    typer.echo("     exec cs2bot_match")
    typer.echo("  Opcional, en otra terminal:")
    typer.echo("     python -m cs2bot.main gsi-listen --record")
    typer.echo("")
    typer.secho(
        "Nota: CS2 debe lanzarse con -insecure en un servidor local offline contra bots. "
        "Nunca usar en matchmaking.",
        fg=typer.colors.YELLOW,
    )
    typer.echo("Nota: los cvars de CS2 cambian entre actualizaciones. 'Unknown command' es inofensivo, pero reportalo.")


@app.command("nav-info")
def nav_info(
    config_path: Path = typer.Option(DEFAULT_CONFIG_PATH, "--config", "-c", help=CONFIG_OPTION_HELP),
    mesh_path: Path | None = typer.Option(None, "--mesh", help="Ruta a .nav (default data/nav/de_dust2.nav)"),
) -> None:
    """Info de navmesh: NV NA bbox aristas componentes mayor + verifica 8 coords."""
    cfg = _load(config_path)
    eye = float(getattr(cfg.nav, "eye_height_u", 58.0))
    default_mesh = Path("data/nav/de_dust2.nav")
    mp = mesh_path or Path(getattr(cfg.nav, "mesh_path", str(default_mesh)))
    if not mp.exists():
        typer.secho(f"No se encontró navmesh en {mp} (esperado NV=3015 NA=2242). Verifica data/nav/de_dust2.nav", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from None
    from cs2bot.nav.navmesh import load_navmesh
    try:
        mesh = load_navmesh(mp, eye_height_u=eye)
    except Exception as exc:
        typer.secho(f"Error cargando navmesh: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    bbox = mesh.bbox()
    comps = mesh.components()
    largest = max((len(c) for c in comps), default=0)
    typer.echo(f"NV: {len(mesh.vertices)}")
    typer.echo(f"NA: {len(mesh.areas)}")
    typer.echo(f"bbox: x {bbox['xmin']:.2f}..{bbox['xmax']:.2f} y {bbox['ymin']:.2f}..{bbox['ymax']:.2f} z {bbox['zmin']:.2f}..{bbox['zmax']:.2f}")
    typer.echo(f"aristas: {mesh.edge_count()}")
    typer.echo(f"aristas_compartidas_unicas: {mesh.edge_count()}")
    typer.echo(f"pares_de_areas_unicos: {mesh.neighbor_pair_count()}")
    typer.echo(f"aristas_dirigidas: {mesh.directed_edge_count()}")
    typer.echo(f"componentes: {len(comps)}")
    typer.echo(f"mayor: {largest}")
    # verificación 8 coords reales
    coords = [
        (-346.17,472.15,59.15),
        (642.65,1070.35,64.90),
        (1083.50,917.45,62.81),
        (1355.48,861.93,54.40),
        (1409.49,1236.80,52.92),
        (1415.01,1924.24,53.85),
        (1371.34,2138.29,58.09),
        (1169.50,2893.21,191.00),
    ]
    for (x,y,z) in coords:
        area = mesh.area_at(x,y,z)
        if area is None:
            typer.echo(f"coord ({x},{y},{z}) -> None (fuera)")
        else:
            typer.echo(f"coord ({x},{y},{z}) -> area {area.index} center {area.center[0]:.1f},{area.center[1]:.1f},{area.center[2]:.1f}")
    # also check specific bbox extents for test sanity
    # expected x -2202..1786 y -1161..3116 z -182..196 approx (allow small tolerance)
    # no exit error, just print


@app.command("nav-route")
def nav_route(
    config_path: Path = typer.Option(DEFAULT_CONFIG_PATH, "--config", "-c", help=CONFIG_OPTION_HELP),
    from_pos: str = typer.Option(..., "--from", help="Origen X,Y,Z"),
    to_pos: str = typer.Option(..., "--to", help="Destino X,Y,Z"),
    mesh_path: Path | None = typer.Option(None, "--mesh", help="Ruta a .nav (default data/nav/de_dust2.nav)"),
) -> None:
    """Calcula ruta A* entre dos puntos."""
    def parse_tri(s: str) -> tuple[float,float,float]:
        parts = s.split(",")
        if len(parts) != 3:
            typer.secho(f"Formato --from/--to debe ser X,Y,Z, recibido '{s}'", fg=typer.colors.RED, err=True)
            raise typer.Exit(code=1)
        try:
            return (float(parts[0]), float(parts[1]), float(parts[2]))
        except ValueError:
            typer.secho(f"Coordenadas inválidas '{s}'", fg=typer.colors.RED, err=True)
            raise typer.Exit(code=1)
    cfg = _load(config_path)
    eye = float(getattr(cfg.nav, "eye_height_u", 58.0))
    default_mesh = Path("data/nav/de_dust2.nav")
    mp = mesh_path or Path(getattr(cfg.nav, "mesh_path", str(default_mesh)))
    if not mp.exists():
        typer.secho(f"No se encontró navmesh en {mp}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)
    from cs2bot.nav.navmesh import load_navmesh
    from cs2bot.nav.router import NavRouter, path_length_2d
    try:
        mesh = load_navmesh(mp, eye_height_u=eye)
    except Exception as exc:
        typer.secho(f"Error cargando navmesh: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    f = parse_tri(from_pos)
    t = parse_tri(to_pos)
    router = NavRouter(mesh)
    a_from = mesh.area_at(f[0], f[1], f[2])
    a_to = mesh.area_at(t[0], t[1], t[2])
    if a_from is None:
        typer.secho(f"No se encontró área origen para {f}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)
    if a_to is None:
        typer.secho(f"No se encontró área destino para {t}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)
    typer.echo(f"origen: {f} -> área {a_from.index} centro {a_from.center}")
    typer.echo(f"destino: {t} -> área {a_to.index} centro {a_to.center}")
    waypoints = router.navmesh_path_between(f, t)
    if waypoints is None:
        typer.secho("No hay camino entre origen y destino (bloqueado o componentes distintos)", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)
    length = path_length_2d(waypoints)
    typer.echo(f"waypoints: {len(waypoints)}")
    typer.echo(f"longitud: {length:.2f}")
    # primeros 5
    for i, wp in enumerate(waypoints[:5]):
        typer.echo(f"  {i}: {wp[0]:.2f},{wp[1]:.2f},{wp[2]:.2f}")
    if len(waypoints) > 5:
        typer.echo(f"  ... +{len(waypoints)-5} más")


@app.command("nav-report")
def nav_report(
    log_path: Path = typer.Option(Path("runs/agent/log.jsonl"), "--log", help="Ruta a log.jsonl (archivo o carpeta)"),
    output: Path | None = typer.Option(None, "--output", "-o", help="Archivo salida (default stdout)"),
    log_arg: Path | None = typer.Argument(None, help="Ruta a log.jsonl (archivo o carpeta) — alias posicional de --log"),
) -> None:
    """Genera reporte navegación desde log.jsonl con thresholds fijos. Acepta archivo o carpeta en --log o posicional."""
    import json, statistics, sys
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    # resolver --log vs posicional: si posicional dado, usa ese; si ambos, posicional gana
    effective = Path(log_arg) if log_arg is not None else Path(log_path)
    lp = Path(effective)
    # si es carpeta, buscar log.jsonl dentro
    if lp.is_dir():
        cand = lp / "log.jsonl"
        if cand.exists():
            lp = cand
        else:
            # buscar cualquier log.jsonl recursivo? usar primero
            found = list(lp.rglob("log.jsonl"))
            if found:
                lp = found[0]
            else:
                typer.secho(f"No existe log {lp} (carpeta sin log.jsonl)", fg=typer.colors.RED, err=True)
                raise typer.Exit(code=1)
    if not lp.exists():
        typer.secho(f"No existe log {lp}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)
    try:
        lines = lp.read_text(encoding="utf-8").splitlines()
    except Exception as e:
        typer.secho(f"Error leyendo {lp}: {e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)
    entries = []
    for ln in lines:
        try:
            entries.append(json.loads(ln))
        except:
            continue
    if not entries:
        typer.echo("log vacío")
        raise typer.Exit(code=0)
    # duration: last t - first t
    t0 = float(entries[0].get("t", entries[0].get("time", 0)))
    t1 = float(entries[-1].get("t", entries[-1].get("time", t0)))
    duration = t1 - t0 if t1>t0 else len(entries)*0.17
    # distance: sum deltas distinct ignore >300u
    dist = 0.0
    prev = None
    for e in entries:
        x = e.get("x", e.get("pos_x"))
        y = e.get("y", e.get("pos_y"))
        if x is None or y is None:
            continue
        if prev is not None:
            dx = float(x)-float(prev[0]); dy = float(y)-float(prev[1])
            d = (dx*dx+dy*dy)**0.5
            if d <= 300:
                # distinct check: if same as prev, ignore? spec says deltas distinct
                if abs(dx)>1e-6 or abs(dy)>1e-6:
                    dist += d
            prev = (float(x), float(y))
        else:
            prev = (float(x), float(y))
    # mean PATROL vel: need PATROL entries with pos
    patrol_entries = [e for e in entries if e.get("state")=="PATROL" or e.get("action_state")=="PATROL"]
    # if no state, use all
    if not patrol_entries:
        patrol_entries = entries
    # compute mean vel for PATROL via deltas
    vels = []
    prev2 = None
    prev_t = None
    for e in patrol_entries:
        x = e.get("x", e.get("pos_x")); y = e.get("y", e.get("pos_y")); t = float(e.get("t", e.get("time", 0)))
        if x is None or y is None:
            continue
        if prev2 is not None and prev_t is not None:
            dx=float(x)-float(prev2[0]); dy=float(y)-float(prev2[1]); dt=t-prev_t
            if dt>0:
                d=(dx*dx+dy*dy)**0.5
                if d<=300 and (abs(dx)>1e-6 or abs(dy)>1e-6):
                    vels.append(d/dt)
        prev2=(float(x), float(y)); prev_t=t
    mean_vel = sum(vels)/len(vels) if vels else 0.0
    # movement fraction >=70%: fracción PATROL con vel>50 via distinct deltas
    move_time=0.0
    total_patrol_time=0.0
    # estimate total patrol time as duration * (patrol_entries/len(entries))
    total_patrol_time = duration * len(patrol_entries)/len(entries) if entries else duration
    for i in range(1,len(patrol_entries)):
        e0=patrol_entries[i-1]; e1=patrol_entries[i]
        x0=e0.get("x",e0.get("pos_x")); y0=e0.get("y",e0.get("pos_y")); t0f=float(e0.get("t",e0.get("time",0)))
        x1=e1.get("x",e1.get("pos_x")); y1=e1.get("y",e1.get("pos_y")); t1f=float(e1.get("t",e1.get("time",0)))
        if x0 is None or y0 is None or x1 is None or y1 is None:
            continue
        dx=float(x1)-float(x0); dy=float(y1)-float(y0); dt=t1f-t0f
        if dt<=0: continue
        d=(dx*dx+dy*dy)**0.5
        if d>300: continue
        if abs(dx)<1e-6 and abs(dy)<1e-6:
            continue
        vel=d/dt if dt>0 else 0
        if vel>50:
            move_time+=dt
    move_frac = (move_time/total_patrol_time*100) if total_patrol_time>0 else 0
    # stalls >=1.5s in PATROL with goal
    stalls=0
    # detect windows where vel<20? Simplified: displacement <40 in 3s with goal and PATROL
    # Use pos_history distinct
    # Build list of (t,x,y,has_goal)
    hist=[]
    for e in entries:
        if e.get("state")!="PATROL" and e.get("action_state")!="PATROL":
            continue
        x=e.get("x",e.get("pos_x")); y=e.get("y",e.get("pos_y")); t=float(e.get("t",e.get("time",0)))
        # None-safe: campo ausente o None => sin dato, no rompe (P4)
        nav_goal = e.get("nav_goal_area")
        nav_len = e.get("nav_path_len")
        # tratar None como 0/"sin dato": si ambos falsy/None => no goal
        try:
            has_goal = (nav_goal is not None) or (nav_len is not None and int(nav_len) > 0)
        except (TypeError, ValueError):
            has_goal = False
        if x is not None and y is not None:
            hist.append((t,float(x),float(y),has_goal))
    # sliding window 1.5s
    for i in range(len(hist)):
        t0,x0,y0,g0=hist[i]
        if not g0: continue
        for j in range(i+1,len(hist)):
            t1,x1,y1,g1=hist[j]
            dt=t1-t0
            if dt<1.5-1e-6: continue
            if dt>1.5+0.2: break
            d=((x1-x0)**2+(y1-y0)**2)**0.5
            if d<40:
                stalls+=1
                break
    # max without goal (None-safe)
    max_without=0.0
    cur_start=None
    for e in entries:
        nav_goal = e.get("nav_goal_area")
        nav_len = e.get("nav_path_len")
        try:
            has_goal = (nav_goal is not None) or (nav_len is not None and int(nav_len) > 0)
        except (TypeError, ValueError):
            has_goal = False
        t=float(e.get("t",e.get("time",0)))
        if not has_goal:
            if cur_start is None:
                cur_start=t
        else:
            if cur_start is not None:
                dur=t-cur_start
                if dur>max_without: max_without=dur
                cur_start=None
    if cur_start is not None:
        dur=t1-cur_start
        if dur>max_without: max_without=dur
    # unique areas
    uniq=len(set(e.get("nav_area") for e in entries if e.get("nav_area") is not None))
    # A-B-A <20s
    aba=0
    # build area visit order with time
    visits=[]
    for e in entries:
        a=e.get("nav_area")
        if a is not None:
            try:
                visits.append((float(e.get("t", e.get("time",0))), int(a)))
            except (TypeError, ValueError):
                continue
    # detect A-B-A immediate
    for i in range(len(visits)-2):
        t0,a0=visits[i]; t1,a1=visits[i+1]; t2,a2=visits[i+2]
        if a0==a2 and a0!=a1 and (t2-t0)<20:
            aba+=1
    aba_per_min = aba/(duration/60) if duration>0 else 0
    # outside frames
    outside=sum(1 for e in entries if e.get("nav_area") is None and e.get("pos_valid"))
    # median heading_err
    herrs=[abs(float(e.get("nav_heading_err_deg",0))) for e in entries if e.get("nav_heading_err_deg") is not None]
    median_herr=statistics.median(herrs) if herrs else 0.0
    thresholds={
        "vel>=120": mean_vel>=120,
        "move>=70": move_frac>=70,
        "stalls0": stalls==0,
        "max<=3.0": max_without<=3.0,
        "outside0": outside==0,
        "median<=15": median_herr<=15,
        "retro<=2/min": aba_per_min<=2,
    }
    # output
    out_lines=[]
    out_lines.append(f"duration: {duration:.1f}s")
    out_lines.append(f"distance: {dist:.1f}u")
    out_lines.append(f"mean PATROL vel: {mean_vel:.1f} (thr 120) {'PASS' if thresholds['vel>=120'] else 'FAIL'}")
    out_lines.append(f"movement >=70%: {move_frac:.1f}% {'PASS' if thresholds['move>=70'] else 'FAIL'}")
    out_lines.append(f"stalls >=1.5s in PATROL with goal: {stalls} {'PASS' if thresholds['stalls0'] else 'FAIL'}")
    out_lines.append(f"max without goal: {max_without:.1f}s {'PASS' if thresholds['max<=3.0'] else 'FAIL'}")
    out_lines.append(f"unique areas: {uniq}")
    out_lines.append(f"A-B-A<20s: {aba} ({aba_per_min:.1f}/min) {'PASS' if thresholds['retro<=2/min'] else 'FAIL'}")
    out_lines.append(f"outside frames: {outside} {'PASS' if thresholds['outside0'] else 'FAIL'}")
    out_lines.append(f"median |heading_err|: {median_herr:.1f} {'PASS' if thresholds['median<=15'] else 'FAIL'}")
    overall="PASS" if all(thresholds.values()) else "FAIL"
    out_lines.append(f"overall: {overall}")
    text="\n".join(out_lines)
    if output:
        Path(output).write_text(text+"\n", encoding="utf-8")
        typer.echo(f"Reporte escrito en {output}")
    typer.echo(text)

@app.command("launch-options")

def launch_options(
    config_path: Path = typer.Option(
        DEFAULT_CONFIG_PATH,
        "--config",
        "-c",
        help=CONFIG_OPTION_HELP,
    ),
    windowed: bool = typer.Option(
        True,
        "--windowed/--fullscreen",
        help="Modo ventana sin bordes.",
    ),
) -> None:
    """Imprime las launch options recomendadas."""
    cfg = _load(config_path)
    try:
        from cs2bot.match.cfg import render_launch_options
    except Exception as exc:
        typer.secho(f"Error al cargar el módulo de partida: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    opts = render_launch_options(cfg, windowed=windowed)
    typer.echo(opts)


@app.command("collect-frames")
def collect_frames(
    config_path: Path = typer.Option(
        DEFAULT_CONFIG_PATH,
        "--config",
        "-c",
        help=CONFIG_OPTION_HELP,
    ),
    seconds: float = typer.Option(
        300.0,
        "--seconds",
        "-s",
        min=0.0,
        help="Segundos a recolectar.",
    ),
    interval: float = typer.Option(
        0.5,
        "--interval",
        min=0.0,
        help="Intervalo entre capturas en segundos.",
    ),
    out_dir: Path | None = typer.Option(
        None,
        "--out-dir",
        help="Carpeta de salida (por defecto data/frames/<timestamp>/).",
    ),
    min_diff: float = typer.Option(
        0.02,
        "--min-diff",
        min=0.0,
        max=1.0,
        help="Diferencia mínima para guardar (0..1).",
    ),
    gsi: bool = typer.Option(
        False,
        "--gsi/--no-gsi",
        help="Filtrar por GSI (solo vivo y en partida).",
    ),
    max_frames: int | None = typer.Option(
        None,
        "--max-frames",
        min=1,
        help="Máximo de frames a guardar.",
    ),
) -> None:
    """Recolecta frames con deduplicación y GSI opcional."""
    cfg = _load(config_path)

    # Manejar emergencia F10 sin romper en Linux
    emergency = None
    try:
        from cs2bot.control.emergency import EmergencyStop

        try:
            emergency = EmergencyStop(cfg.input.emergency_key)
            # No iniciar aún; se iniciará si es posible
            try:
                emergency.start()
            except Exception:
                emergency = None
        except Exception:
            emergency = None
    except Exception:
        emergency = None

    # Preparar salida
    if out_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        target_dir = PROJECT_ROOT / "data" / "frames" / stamp
    else:
        target_dir = Path(out_dir)

    try:
        from cs2bot.safety import assert_not_steamapps

        assert_not_steamapps(target_dir)
    except ValueError as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    try:
        target_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        typer.secho(f"No se pudo crear {target_dir}: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    # Inicializar captura
    try:
        from cs2bot.capture.screen import CaptureError, ScreenCapture
    except Exception as exc:
        typer.secho(f"Error al cargar captura: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    try:
        capture = ScreenCapture(cfg)
    except Exception as exc:
        typer.secho(f"Error de captura: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    # GSI opcional
    gsi_server = None
    if gsi:
        try:
            from cs2bot.gsi.server import GSIServer

            gsi_server = GSIServer(cfg)
            gsi_server.start()
            typer.echo(f"GSI escuchando en http://{cfg.gsi.host}:{gsi_server.port} (filtro activo)")
        except Exception as exc:
            typer.secho(f"Error al iniciar GSI: {exc}", fg=typer.colors.RED, err=True)
            raise typer.Exit(code=1) from exc

    # Importar lógica pura
    try:
        from cs2bot.collect import frame_difference
        from cs2bot.collect.collector import _extract_gsi_info, _should_save_gsi
    except Exception as exc:
        typer.secho(f"Error al cargar colector: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    import cv2  # type: ignore[import-untyped]
    import json

    typer.echo(f"Guardando en: {target_dir}")
    typer.echo(f"Intervalo {interval}s, min-diff {min_diff}, GSI {'on' if gsi else 'off'}")
    if emergency:
        typer.echo(f"Presioná {cfg.input.emergency_key} para parar (emergencia)")

    start = time.perf_counter()
    wall_start = time.time()
    last_saved = None
    saved = 0
    skipped_dup = 0
    skipped_gsi = 0
    last_progress = start
    gsi_warned = False
    gsi_start = time.time()

    meta_path = target_dir / "meta.jsonl"
    # Abrir meta
    try:
        meta_file = open(meta_path, "w", encoding="utf-8", newline="\n")
    except OSError as exc:
        typer.secho(f"No se pudo crear meta.jsonl: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    # Context para captura y gsi
    try:
        with capture:
            # Bucle principal
            while True:
                now_wall = time.time()
                now_perf = time.perf_counter()
                elapsed = now_perf - start
                if seconds is not None and elapsed >= seconds:
                    break
                if max_frames is not None and saved >= max_frames:
                    break
                if emergency and emergency.triggered:
                    typer.echo("\nEmergencia F10 detectada, parando.")
                    break

                # GSI warning 10s
                if gsi and not gsi_warned and gsi_server:
                    if gsi_server.latest() is None and (now_wall - gsi_start) > 10.0:
                        typer.secho(
                            "Aún no llegaron datos de GSI en 10s. ¿copiaste el cfg de GSI? ¿CS2 está en partida?",
                            fg=typer.colors.YELLOW,
                        )
                        gsi_warned = True

                # Captura
                try:
                    frame = capture.grab()
                except Exception as exc:
                    typer.secho(f"Error de captura: {exc}", fg=typer.colors.RED, err=True)
                    raise typer.Exit(code=1) from exc

                # GSI filtro
                gsi_info = None
                if gsi:
                    state = gsi_server.latest() if gsi_server else None
                    if not _should_save_gsi(state, now_wall):
                        skipped_gsi += 1
                        # Dormir interrumpible
                        if emergency:
                            if emergency.wait(timeout=interval):
                                break
                        else:
                            time.sleep(interval)
                        continue
                    gsi_info = _extract_gsi_info(state)
                else:
                    gsi_info = None

                # Dedup
                if last_saved is not None:
                    try:
                        diff = frame_difference(last_saved, frame)
                    except Exception:
                        diff = 1.0
                    if diff < min_diff:
                        skipped_dup += 1
                        if emergency:
                            if emergency.wait(timeout=interval):
                                break
                        else:
                            time.sleep(interval)
                        continue

                # Guardar
                fname = f"frame_{saved+1:06d}.jpg"
                fpath = target_dir / fname
                try:
                    ok = cv2.imwrite(str(fpath), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                    if not ok:
                        raise IOError(f"No se pudo guardar {fpath}")
                except Exception as exc:
                    typer.secho(f"Error al guardar {fpath}: {exc}", fg=typer.colors.RED, err=True)
                    raise typer.Exit(code=1) from exc

                entry = {"file": fname, "t": round(now_wall - wall_start, 3), "gsi": gsi_info}
                meta_file.write(json.dumps(entry, ensure_ascii=False) + "\n")
                meta_file.flush()

                # Guardar copia para dedup
                try:
                    last_saved = frame.copy()
                except Exception:
                    last_saved = frame

                saved += 1

                # Progreso cada 1s
                if now_perf - last_progress >= 1.0:
                    typer.echo(f"[{elapsed:.0f}s] guardados:{saved}  dup:{skipped_dup}  gsi_skip:{skipped_gsi}")
                    last_progress = now_perf

                # Intervalo
                if emergency:
                    if emergency.wait(timeout=interval):
                        break
                else:
                    time.sleep(interval)

    except KeyboardInterrupt:
        typer.echo("\nInterrumpido por Ctrl+C.")
    except typer.Exit:
        raise
    except Exception as exc:
        typer.secho(f"Error inesperado: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    finally:
        try:
            meta_file.close()
        except Exception:
            pass
        if gsi_server:
            try:
                gsi_server.stop()
            except Exception:
                pass
        if emergency:
            try:
                emergency.stop()
            except Exception:
                pass
        try:
            capture.close()
        except Exception:
            pass

    typer.echo(f"Resumen: guardados {saved}, duplicados {skipped_dup}, gsi_filtrados {skipped_gsi} en {target_dir}")
    if saved == 0:
        typer.secho("No se guardó ningún frame. ¿La deduplicación es muy estricta o el filtro GSI bloquea?", fg=typer.colors.YELLOW)


@app.command("label")
def label(
    dir: Path = typer.Option(..., "--dir", "-d", help="Carpeta de sesión con imágenes."),
    only_unreviewed: bool = typer.Option(
        True,
        "--only-unreviewed/--all",
        help="Solo imágenes sin .txt.",
    ),
    min_size: int = typer.Option(
        8,
        "--min-size",
        min=1,
        help="Tamaño mínimo de caja en píxeles.",
    ),
    start: int | None = typer.Option(
        None,
        "--start",
        min=1,
        help="Índice del frame inicial (1-indexado, 1..N).",
    ),
    review: bool = typer.Option(
        False,
        "--review",
        help="Incluir también los frames ya etiquetados (por defecto solo no revisados).",
    ),
) -> None:
    """Etiquetador YOLO con OpenCV."""
    # Sin assert_safe_environment (no envía input)
    p = Path(dir)
    if not p.exists() or not p.is_dir():
        typer.secho(f"Directorio no existe: {p}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)

    # Verificar que hay imágenes
    try:
        from cs2bot.labeling.store import list_images
    except Exception as exc:
        typer.secho(f"Error al cargar etiquetado: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    imgs = list_images(p)
    if not imgs:
        typer.secho(f"No hay imágenes en {p}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)

    # Intentar GUI: usar helper centralizado para que los tests puedan mockearlo
    try:
        from cs2bot.labeling.gui import _has_display

        if not _has_display():
            raise RuntimeError("no hay interfaz gráfica disponible")
    except RuntimeError as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    except Exception as exc:
        typer.secho(f"no hay interfaz gráfica disponible: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    try:
        from cs2bot.labeling.gui import run_label_gui
    except Exception as exc:
        typer.secho(f"Error al cargar GUI: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    try:
        run_label_gui(p, only_unreviewed=only_unreviewed, min_size=min_size, start=start, review=review)
    except ValueError as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc
    except RuntimeError as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    except KeyboardInterrupt:
        typer.echo("\nInterrumpido.")
    except Exception as exc:
        typer.secho(f"Error en etiquetado: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc


@app.command("dataset-stats")
def dataset_stats(
    src: Path = typer.Option(..., "--src", help="Carpeta raíz con imágenes (recursivo)."),
    classes: str = typer.Option("two", "--classes", help="Modo de clases: two (ct/t) o single (player)."),
) -> None:
    """Muestra estadísticas del dataset etiquetado."""
    if classes not in ("two", "single"):
        typer.secho(f"Valor invalido para --classes: '{classes}'. Validos: two, single", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)
    p = Path(src)
    if not p.exists():
        typer.secho(f"No existe: {p}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)

    try:
        from cs2bot.dataset.stats import dataset_stats as stats_fn
        from cs2bot.vision.classes import CLASS_NAMES
    except Exception as exc:
        typer.secho(f"Error al cargar dataset: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    info = stats_fn(p, classes=classes)
    if info["errors"]:
        typer.secho("Errores de validación:", fg=typer.colors.RED, err=True)
        for e in info["errors"]:
            typer.echo(f"  {e}", err=True)
        raise typer.Exit(code=1)

    typer.echo(f"Imágenes totales: {info['total']}")
    typer.echo(f"Revisadas: {info['reviewed_count']}  Sin revisar: {info['unreviewed_count']}")
    if info["reviewed_count"] > 0:
        pct_empty = info["empty_images"] / info["reviewed_count"] * 100 if info["reviewed_count"] else 0
        typer.echo(f"Vacías (negativas): {info['empty_images']} ({pct_empty:.1f}%)")
    typer.echo(f"Cajas totales: {info['total_boxes']}")
    for cid, cnt in info["boxes_per_class"].items():
        typer.echo(f"  {CLASS_NAMES[cid]} ({cid}): {cnt}")
    if classes == "single":
        player_total = info.get("player_total", sum(info["boxes_per_class"].values()))
        typer.echo(f"  player (unificado): {player_total}")

    if info["warnings"]:
        typer.secho("Avisos:", fg=typer.colors.YELLOW)
        for w in info["warnings"]:
            typer.echo(f"  - {w}")

    # Si hay errores, ya salimos arriba


@app.command("dataset-prepare")
def dataset_prepare(
    src: Path = typer.Option(..., "--src", help="Carpeta raíz con imágenes."),
    out: Path = typer.Option(..., "--out", help="Carpeta de salida dataset."),
    val_fraction: float = typer.Option(0.2, "--val-fraction", min=0.0, max=1.0, help="Fracción val."),
    block_size: int = typer.Option(20, "--block-size", min=1, help="Tamaño de bloque."),
    seed: int = typer.Option(0, "--seed", help="Seed para split determinista."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Solo mostrar, no escribir."),
    force: bool = typer.Option(False, "--force", help="Sobrescribir salida si existe."),
    classes: str = typer.Option("two", "--classes", help="Modo de clases: two (ct/t) o single (player)."),
) -> None:
    """Prepara dataset YOLO con split por bloques."""
    if classes not in ("two", "single"):
        typer.secho(f"Valor invalido para --classes: '{classes}'. Validos: two, single", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)
    p_src = Path(src)
    p_out = Path(out)

    if not p_src.exists():
        typer.secho(f"No existe src: {p_src}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)

    try:
        from cs2bot.dataset.prepare import prepare_dataset
        from cs2bot.dataset.stats import scan_dataset
    except Exception as exc:
        typer.secho(f"Error al cargar dataset: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    # Validar primero para no crear nada si hay errores
    scan = scan_dataset(p_src)
    if scan["errors"]:
        typer.secho("Errores de validación:", fg=typer.colors.RED, err=True)
        for e in scan["errors"]:
            typer.echo(f"  {e}", err=True)
        raise typer.Exit(code=1)

    try:
        result = prepare_dataset(
            p_src, p_out, val_fraction=val_fraction, block_size=block_size, seed=seed, dry_run=dry_run, force=force, classes=classes
        )
    except FileExistsError as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    except ValueError as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    except Exception as exc:
        typer.secho(f"Error inesperado: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    if result.get("errors"):
        typer.secho("Errores:", fg=typer.colors.RED, err=True)
        for e in result["errors"]:
            typer.echo(f"  {e}", err=True)
        raise typer.Exit(code=1)

    if dry_run:
        typer.echo(f"[dry-run] revisadas: {result['reviewed']}  bloques: {result['blocks']}")
        typer.echo(f"  train: {result['train']}  val: {result['val']}  (val_blocks {result['val_blocks']})")
        if result.get("train_boxes_per_class") is not None:
            tb = result["train_boxes_per_class"]
            vb = result["val_boxes_per_class"]
            if classes == "single":
                typer.echo(f"  train cajas: player={tb.get(0,0)}")
                typer.echo(f"  val cajas:   player={vb.get(0,0)}")
            else:
                typer.echo(f"  train cajas: ct={tb.get(0,0)} t={tb.get(1,0)} (total {sum(tb.values())})")
                typer.echo(f"  val cajas:   ct={vb.get(0,0)} t={vb.get(1,0)} (total {sum(vb.values())})")
            typer.echo(f"  duplicadas eliminadas (IoU>0.9): {result.get('dedup_removed',0)}")
        if result.get("warnings"):
            for w in result["warnings"]:
                typer.secho(f"Aviso: {w}", fg=typer.colors.YELLOW)
        return

    if not result.get("created"):
        typer.secho("No se creó el dataset.", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)

    typer.echo(f"Dataset creado en {p_out}")
    typer.echo(f"  train: {result['train']}  val: {result['val']}  bloques: {result['blocks']}")
    typer.echo(f"  dataset.yaml: {p_out / 'dataset.yaml'}")
    typer.echo(f"  duplicadas eliminadas (IoU>0.9): {result.get('dedup_removed',0)}")
    if result.get("train_on_disk") is not None:
        typer.echo(f"  en disco train: {result['train_on_disk']} img / {result['train_labels_on_disk']} lbl")
        typer.echo(f"  en disco val:   {result['val_on_disk']} img / {result['val_labels_on_disk']} lbl")
        typer.echo(f"  verificación: train/val sin solapamiento, imágenes==etiquetas ✓")
    if result.get("train_boxes_per_class") is not None:
        tb = result["train_boxes_per_class"]
        vb = result["val_boxes_per_class"]
        if classes == "single":
            typer.echo(f"  train cajas: player={tb.get(0,0)}")
            typer.echo(f"  val cajas:   player={vb.get(0,0)}")
        else:
            typer.echo(f"  train cajas: ct={tb.get(0,0)} t={tb.get(1,0)}")
            typer.echo(f"  val cajas:   ct={vb.get(0,0)} t={vb.get(1,0)}")
    if result.get("warnings"):
        for w in result["warnings"]:
            typer.secho(f"Aviso: {w}", fg=typer.colors.YELLOW)


def _require_vision_extra() -> None:
    """Verifica que ultralytics esté disponible, si no mensaje claro."""
    try:
        import importlib.util

        if importlib.util.find_spec("ultralytics") is None:
            raise ImportError
        # también verificar torch si existe
        if importlib.util.find_spec("torch") is None:
            # ultralytics depende de torch, pero puede no estar
            pass
    except Exception:
        typer.secho(
            'Falta el extra de visión. Instalá con: pip install -e ".[vision]"',
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)


def _resolve_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            return "0"
        return "cpu"
    except Exception:
        return "cpu"


@app.command("detector-train")
def detector_train(
    data: Path = typer.Option(..., "--data", help="Ruta a dataset.yaml."),
    model: str = typer.Option("yolov8n.pt", "--model", help="Modelo base (yolov8n.pt). Nota: ultralytics descarga los pesos base de Internet la primera vez."),
    epochs: int = typer.Option(50, "--epochs", min=1, help="Épocas."),
    imgsz: int = typer.Option(640, "--imgsz", min=32, help="Tamaño de imagen."),
    batch: int = typer.Option(16, "--batch", min=1, help="Batch size."),
    device: str = typer.Option("auto", "--device", help="Dispositivo: auto, cpu, 0, etc."),
    project: Path = typer.Option(Path("runs/detect"), "--project", help="Carpeta de proyecto."),
    name: str = typer.Option("cs2bot", "--name", help="Nombre del experimento."),
    patience: int = typer.Option(20, "--patience", min=1, help="Patience para early stopping."),
    yes: bool = typer.Option(False, "--yes", help="No pedir confirmación ante avisos."),
) -> None:
    """Entrena el detector YOLO."""
    _require_vision_extra()
    # safety para project
    try:
        from cs2bot.safety import assert_not_steamapps

        assert_not_steamapps(project)
    except ValueError as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    # preflight
    try:
        from cs2bot.vision.training import preflight_dataset
    except Exception as exc:
        typer.secho(f"Error al cargar training: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    msgs = preflight_dataset(data)
    errors = [m for m in msgs if m.startswith("error:")]
    warnings = [m for m in msgs if m.startswith("aviso:")]
    if errors:
        typer.secho("Errores de preflight:", fg=typer.colors.RED, err=True)
        for e in errors:
            typer.echo(f"  {e}", err=True)
        raise typer.Exit(code=1)
    if warnings:
        typer.secho("Avisos:", fg=typer.colors.YELLOW)
        for w in warnings:
            typer.echo(f"  {w}")
        if not yes:
            if not typer.confirm("¿Continuar de todas formas?"):
                typer.echo("Cancelado.")
                raise typer.Exit(code=1)

    resolved = _resolve_device(device)
    typer.echo(f"Dispositivo: {resolved} (solicitado: {device})")
    if resolved == "cpu":
        typer.secho(
            f"Aviso: entrenar en CPU es más lento que en GPU (dispositivo: {resolved}). Sugerencia: usá GPU si está disponible o reducí --epochs/--imgsz.",
            fg=typer.colors.YELLOW,
        )
    # Aviso CS2
    try:
        from cs2bot.safety import is_cs2_running

        if is_cs2_running():
            typer.secho(
                "Aviso: CS2 está corriendo. No conviene entrenar con CS2 abierto (compite por la GPU).",
                fg=typer.colors.YELLOW,
            )
    except Exception:
        pass

    # Preparar args
    try:
        from cs2bot.vision.training import build_train_args
    except Exception as exc:
        typer.secho(f"Error al cargar training: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    # Resolver project a absoluta para evitar duplicación runs/detect/runs/detect en Windows
    project_abs = Path(project).resolve()
    try:
        from cs2bot.safety import assert_not_steamapps

        assert_not_steamapps(project_abs)
    except ValueError as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    args = build_train_args(
        data_yaml=data,
        model=model,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=resolved,
        project=str(project_abs),
        name=name,
        patience=patience,
    )

    # Entrenar (lazy)
    try:
        from ultralytics import YOLO  # type: ignore

        typer.echo(f"Entrenando con {model} por {epochs} épocas (imgsz {imgsz}, batch {batch})...")
        yolo_model = YOLO(model)
        typer.echo(f"Nota: si es la primera vez, ultralytics descargará {model} de Internet.")
        results = yolo_model.train(**args)
        # Usar ruta real de trainer.save_dir / results.save_dir (no reconstruida)
        save_dir = None
        try:
            if hasattr(yolo_model, "trainer") and getattr(yolo_model, "trainer", None) is not None:
                trainer = yolo_model.trainer
                if hasattr(trainer, "save_dir"):
                    save_dir = Path(trainer.save_dir)
        except Exception:
            pass
        if save_dir is None and results is not None:
            try:
                if hasattr(results, "save_dir"):
                    save_dir = Path(results.save_dir)
                elif isinstance(results, dict) and "save_dir" in results:
                    save_dir = Path(results["save_dir"])
            except Exception:
                pass
        if save_dir is None:
            save_dir = project_abs / name
        typer.echo(f"Guardado en: {save_dir}")
        if save_dir.name == "weights":
            best = save_dir / "best.pt"
        else:
            best = save_dir / "weights" / "best.pt"
        if not best.exists():
            candidates = list(Path(save_dir).rglob("best.pt")) if save_dir.exists() else []
            if candidates:
                best = candidates[0]
            else:
                candidates = list(project_abs.rglob("best.pt")) if project_abs.exists() else []
                if candidates:
                    best = candidates[0]
        if best.exists():
            typer.echo(f"best.pt: {best}")
            typer.echo(f"best.pt verificado: {best}")
        else:
            typer.secho(f"best.pt no encontrado: {best} (revisá {save_dir})", fg=typer.colors.YELLOW)
        typer.echo(f"Entrenamiento terminado. best.pt: {best if best.exists() else 'no encontrado (revisá runs/detect)'}")
        # Métricas por clase si disponibles
        try:
            # results puede ser objeto o None
            # Intentar extraer métricas
            metrics = None
            # YOLO train a veces retorna None, pero deja runs
            # Intentar leer si results tiene atributos
            if results is not None:
                # results puede tener .results_dict o similar
                # No inventamos, solo mostramos si existe
                if hasattr(results, "results_dict"):
                    metrics = results.results_dict  # type: ignore
                elif isinstance(results, dict):
                    metrics = results
            if metrics:
                typer.echo(f"Métricas: {metrics}")
            else:
                # Buscar metrics en disco? No, omitir
                pass
        except Exception:
            pass
        # Intentar mostrar métricas por clase si existen en results
        try:
            if results is not None and hasattr(results, "box"):
                # no estándar, skip
                pass
        except Exception:
            pass
    except Exception as exc:
        typer.secho(f"Error durante el entrenamiento: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc




@app.command("export-openvino")
def export_openvino(
    weights: Path = typer.Option(Path("models/v1.pt"), "--weights", help="Ruta a modelo YOLO."),
    imgsz: int = typer.Option(480, "--imgsz", min=32, help="Tamaño de imagen para export."),
) -> None:
    """Exporta modelo a OpenVINO (format=openvino) en models/."""
    if not Path(weights).exists():
        typer.secho(f"No existe weights: {weights}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)
    try:
        from cs2bot.vision.export import export_openvino as _exp
        out = _exp(weights, imgsz=imgsz)
        typer.echo(f"Exportado a: {out}")
    except ImportError as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    except Exception as exc:
        msg=str(exc).lower()
        if "openvino" in msg:
            typer.secho("Falta openvino para exportar. Instalá con: pip install openvino", fg=typer.colors.RED, err=True)
        else:
            typer.secho(f"Error exportando: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
@app.command("detector-eval")
def detector_eval(
    weights: Path = typer.Option(..., "--weights", help="Ruta a best.pt."),
    data: Path = typer.Option(..., "--data", help="Ruta a dataset.yaml."),
    imgsz: int = typer.Option(640, "--imgsz", min=32, help="Tamaño de imagen."),
    device: str = typer.Option("auto", "--device", help="Dispositivo."),
) -> None:
    """Evalúa el detector."""
    _require_vision_extra()
    if not Path(weights).exists():
        typer.secho(f"No existe weights: {weights}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)
    if not Path(data).exists():
        typer.secho(f"No existe data: {data}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)
    resolved = _resolve_device(device)
    typer.echo(f"Dispositivo: {resolved}")
    try:
        from ultralytics import YOLO  # type: ignore

        model = YOLO(str(weights))
        results = model.val(data=str(data), imgsz=imgsz, device=resolved)
        # Mostrar métricas por clase si disponibles
        try:
            # results puede tener box.map etc
            if hasattr(results, "box"):
                box = results.box  # type: ignore
                # box puede tener mp, mr, map50, map
                for attr in ("mp", "mr", "map50", "map"):
                    if hasattr(box, attr):
                        val = getattr(box, attr)
                        typer.echo(f"{attr}: {val}")
                # por clase
                if hasattr(box, "maps"):
                    typer.echo(f"maps por clase: {box.maps}")
            else:
                typer.echo(f"Resultados: {results}")
        except Exception:
            typer.echo(f"Resultados: {results}")
    except Exception as exc:
        typer.secho(f"Error en evaluación: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc


@app.command("detector-predict")
def detector_predict(
    weights: Path = typer.Option(..., "--weights", help="Ruta a best.pt."),
    image: Path | None = typer.Option(None, "--image", help="Imagen individual."),
    dir: Path | None = typer.Option(None, "--dir", help="Carpeta con imágenes."),
    conf: float = typer.Option(0.25, "--conf", min=0.0, max=1.0, help="Umbral de confianza."),
    out_dir: Path | None = typer.Option(None, "--out-dir", help="Carpeta de salida (por defecto runs/predict/<timestamp>/)."),
    device: str = typer.Option("auto", "--device", help="Dispositivo."),
) -> None:
    """Predice sobre imágenes."""
    _require_vision_extra()
    if not Path(weights).exists():
        typer.secho(f"No existe weights: {weights}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)
    if image is None and dir is None:
        typer.secho("Debes indicar --image o --dir", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)
    if image is not None and dir is not None:
        typer.secho("Usá solo uno: --image o --dir", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)

    # Resolver out_dir
    if out_dir is None:
        from datetime import datetime

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out = Path("runs/predict") / stamp
    else:
        out = Path(out_dir)
    try:
        from cs2bot.safety import assert_not_steamapps

        assert_not_steamapps(out)
    except ValueError as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    out.mkdir(parents=True, exist_ok=True)

    resolved = _resolve_device(device)
    typer.echo(f"Dispositivo: {resolved}")

    # Recolectar imágenes
    images: list[Path] = []
    if image is not None:
        if not Path(image).exists():
            typer.secho(f"No existe imagen: {image}", fg=typer.colors.RED, err=True)
            raise typer.Exit(code=1)
        images = [Path(image)]
    else:
        assert dir is not None
        if not Path(dir).exists():
            typer.secho(f"No existe dir: {dir}", fg=typer.colors.RED, err=True)
            raise typer.Exit(code=1)
        for p in Path(dir).iterdir():
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                images.append(p)
        images = sorted(images)
        if not images:
            typer.secho(f"No hay imágenes en {dir}", fg=typer.colors.RED, err=True)
            raise typer.Exit(code=1)

    try:
        from cs2bot.vision.detector import UltralyticsBackend, Detector
        import cv2  # type: ignore
    except Exception as exc:
        typer.secho(f"Error al cargar detector: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    try:
        backend = UltralyticsBackend(weights=str(weights), conf=conf, device=resolved, imgsz=cfg.agent.imgsz)
        detector = Detector(backend)
    except Exception as exc:
        typer.secho(f"Error al cargar modelo: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    # Colores: dinámico para 1 o 2 clases (player o ct/t)
    COLORS = {0: (255, 0, 0), 1: (0, 128, 255)}

    summary_path = out / "predictions.jsonl"
    import json

    with open(summary_path, "w", encoding="utf-8", newline="\n") as out_json:
        for img_path in images:
            img = cv2.imread(str(img_path))
            if img is None:
                typer.secho(f"No se pudo leer {img_path}", fg=typer.colors.YELLOW)
                continue
            try:
                dets = detector.predict(img)
            except Exception as exc:
                typer.secho(f"Error en predicción {img_path}: {exc}", fg=typer.colors.RED, err=True)
                raise typer.Exit(code=1) from exc
            # Dibujar
            vis = img.copy()
            for d in dets:
                color = COLORS.get(d.cls, (0, 255, 0))
                cv2.rectangle(vis, (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2)), color, 2)
                label = f"{d.name} {d.conf:.2f}"
                cv2.putText(vis, label, (int(d.x1), max(10, int(d.y1) - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            out_img = out / img_path.name
            cv2.imwrite(str(out_img), vis)
            # resumen
            entry = {
                "file": img_path.name,
                "detections": [
                    {"cls": d.cls, "name": d.name, "conf": d.conf, "x1": d.x1, "y1": d.y1, "x2": d.x2, "y2": d.y2}
                    for d in dets
                ],
            }
            out_json.write(json.dumps(entry) + "\n")
            typer.echo(f"{img_path.name}: {len(dets)} detecciones")

    typer.echo(f"Resultados en {out}")
    typer.echo(f"Resumen: {summary_path}")


@app.command("detector-bench")
def detector_bench(
    weights: Path = typer.Option(..., "--weights", help="Ruta a best.pt."),
    seconds: float = typer.Option(15.0, "--seconds", min=0.0, help="Segundos a medir."),
    conf: float = typer.Option(0.25, "--conf", min=0.0, max=1.0, help="Umbral."),
    device: str = typer.Option("auto", "--device", help="Dispositivo."),
    save_last: Path | None = typer.Option(None, "--save-last", help="Guardar último frame anotado."),
    save_dir: Path | None = typer.Option(None, "--save-dir", help="Carpeta donde guardar frames anotados muestreados."),
) -> None:
    """Benchmark de captura + inferencia."""
    _require_vision_extra()
    if not Path(weights).exists():
        typer.secho(f"No existe weights: {weights}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)

    # Emergency best-effort
    emergency = None
    try:
        from cs2bot.control.emergency import EmergencyStop
        from cs2bot.config import load_config

        cfg = load_config()
        try:
            emergency = EmergencyStop(cfg.input.emergency_key)
            try:
                emergency.start()
            except Exception:
                emergency = None
        except Exception:
            emergency = None
    except Exception:
        emergency = None

    resolved = _resolve_device(device)
    typer.echo(f"Dispositivo: {resolved}")

    try:
        from cs2bot.config import load_config
        from cs2bot.capture.screen import ScreenCapture, CaptureError
        from cs2bot.vision.detector import UltralyticsBackend, Detector
        import cv2  # type: ignore

        cfg = load_config()
        cap = ScreenCapture(cfg)
    except Exception as exc:
        typer.secho(f"Error al cargar captura/detector: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    try:
        backend = UltralyticsBackend(weights=str(weights), conf=conf, device=resolved, imgsz=cfg.agent.imgsz)
        detector = Detector(backend)
    except Exception as exc:
        typer.secho(f"Error al cargar modelo: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    # Métricas
    import time

    def _percentile(data: list[float], p: float) -> float:
        if not data:
            return 0.0
        s = sorted(data)
        k = (len(s) - 1) * (p / 100)
        f = int(k)
        c = min(f + 1, len(s) - 1)
        if f == c:
            return float(s[f])
        d0 = s[f] * (c - k)
        d1 = s[c] * (k - f)
        return float(d0 + d1)

    COLORS = {0: (255, 0, 0), 1: (0, 128, 255)}

    # Preparar save-dir si se pide
    if save_dir is not None:
        try:
            Path(save_dir).mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            typer.secho(f"Error al crear save-dir {save_dir}: {exc}", fg=typer.colors.RED, err=True)
            raise typer.Exit(code=1) from exc

    try:
        with cap:
            typer.echo(f"Midiendo {seconds}s (F10 para parar)...")
            latencies: list[float] = []
            grab_times: list[float] = []
            e2e_times: list[float] = []
            det_counts: list[int] = []
            confidences: list[float] = []
            timestamps: list[float] = []
            # para resumen
            last_vis = None
            first_latency_ms: float | None = None
            warned_empty = False

            # control de guardado save-dir
            saved_det_count = 0
            last_save_det_time = -1e9
            # para vacíos repartidos: target times espaciados uniformemente
            empty_target_idx = 0
            empty_targets: list[float] = []
            if save_dir is not None and seconds > 0:
                # 10 intervalos equidistantes
                empty_targets = [(i + 0.5) * seconds / 10.0 for i in range(10)]
            saved_empty_count = 0

            # para throughput y first frame handling
            start = time.perf_counter()
            last_print = start
            total_frames = 0

            while True:
                if seconds is not None and (time.perf_counter() - start) >= seconds:
                    break
                if emergency and emergency.triggered:
                    typer.echo("Emergencia F10 detectada.")
                    break

                # capture
                t0 = time.perf_counter()
                try:
                    frame = cap.grab()
                except Exception as exc:
                    typer.secho(f"Error de captura: {exc}", fg=typer.colors.RED, err=True)
                    raise typer.Exit(code=1) from exc
                t1 = time.perf_counter()
                grab_times.append((t1 - t0) * 1000.0)

                # aviso captura vacía (solo una vez, antes de medir)
                if not warned_empty:
                    try:
                        import numpy as np

                        # std bajo indica pantalla casi uniforme (negra/logo)
                        if float(np.std(frame)) < 10.0:
                            typer.secho("La captura parece vacía: ¿está CS2 al frente?", fg=typer.colors.YELLOW)
                        warned_empty = True
                    except Exception:
                        warned_empty = True

                # inference
                t2 = time.perf_counter()
                try:
                    dets = detector.predict(frame)
                except Exception as exc:
                    typer.secho(f"Error de inferencia: {exc}", fg=typer.colors.RED, err=True)
                    raise typer.Exit(code=1) from exc
                t3 = time.perf_counter()
                cur_lat = (t3 - t2) * 1000.0
                latencies.append(cur_lat)
                if first_latency_ms is None:
                    first_latency_ms = cur_lat
                e2e_times.append((t3 - t0) * 1000.0)
                det_counts.append(len(dets))
                timestamps.append(time.perf_counter() - start)
                for d in dets:
                    try:
                        confidences.append(float(d.conf))
                    except Exception:
                        pass

                # visual para save_last y save_dir
                vis = frame.copy()
                for d in dets:
                    color = COLORS.get(d.cls, (0, 255, 0))
                    cv2.rectangle(vis, (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2)), color, 2)
                    cv2.putText(vis, f"{d.name} {d.conf:.2f}", (int(d.x1), max(10, int(d.y1) - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                last_vis = vis
                total_frames += 1

                # guardado save_dir
                if save_dir is not None:
                    elapsed = time.perf_counter() - start
                    nd = len(dets)
                    max_conf = max((float(d.conf) for d in dets), default=0.0)
                    should_save = False
                    if nd >= 1:
                        # máx 1 cada 0.5s, tope 60
                        if saved_det_count < 60 and (elapsed - last_save_det_time) >= 0.5:
                            should_save = True
                            last_save_det_time = elapsed
                    else:
                        # vacíos: hasta 10 repartidos
                        if saved_empty_count < 10 and empty_targets:
                            # si pasamos el target, guardar este
                            if empty_target_idx < len(empty_targets) and elapsed >= empty_targets[empty_target_idx]:
                                should_save = True
                                # avanzar índice hasta superar elapsed para no guardar dos en mismo intervalo
                                # pero si no hay candidatos en intervalo, se perderá; por eso avanzamos uno
                                empty_target_idx += 1
                                # también saltar targets ya superados sin guardar (si hubo det)
                                while empty_target_idx < len(empty_targets) and elapsed >= empty_targets[empty_target_idx] + (seconds / 10.0):
                                    empty_target_idx += 1
                        elif saved_empty_count < 10 and not empty_targets:
                            # seconds==0 o muy corto, fallback simple 1 cada 0.5s
                            if saved_empty_count == 0 or (elapsed - last_save_det_time) >= 0.5:
                                should_save = True

                    if should_save:
                        # nombre: tXXXs_Ndet_cX.XX.jpg
                        # zero-padded 3 dígitos para segundos
                        sec_int = int(elapsed)
                        fname = f"t{sec_int:03d}s_{nd}det_c{max_conf:.2f}.jpg"
                        out_path = Path(save_dir) / fname
                        # evitar colisión: añadir sufijo si existe
                        if out_path.exists():
                            base = out_path.stem
                            suffix = 1
                            while True:
                                cand = Path(save_dir) / f"{base}_{suffix}.jpg"
                                if not cand.exists():
                                    out_path = cand
                                    break
                                suffix += 1
                        try:
                            cv2.imwrite(str(out_path), vis)
                            if nd >= 1:
                                saved_det_count += 1
                            else:
                                saved_empty_count += 1
                                # actualizar last_save_det_time para evitar colisión temporal si usamos fallback?
                                # no necesario para separados
                        except Exception:
                            pass
                    else:
                        # si no guardamos pero es vacío, avanzar target si lo superamos sin oportunidad?
                        # necesitamos avanzar índice aunque no haya vacío en ese slice para no quedarse atascado
                        if nd >= 1 and empty_targets and empty_target_idx < len(empty_targets) and elapsed >= empty_targets[empty_target_idx] + (seconds / 10.0):
                            # perdimos la ventana de ese target (no había vacío), saltar
                            empty_target_idx += 1
                            while empty_target_idx < len(empty_targets) and elapsed >= empty_targets[empty_target_idx]:
                                # si hay varios perdidos, avanzar
                                empty_target_idx += 1

                # progreso 1s
                now = time.perf_counter()
                if now - last_print >= 1.0:
                    typer.echo(f"[{now-start:.0f}s] frames:{total_frames} avg_lat:{detector.avg_latency_ms:.1f}ms dets:{sum(det_counts)/len(det_counts):.1f}")
                    last_print = now

                # interrupción
                if emergency and emergency.wait(timeout=0.01):
                    break

            elapsed = time.perf_counter() - start
            if elapsed <= 0:
                elapsed = 1e-6

            # Métricas con descarte de calentamiento 5s
            WARMUP = 5.0
            # Índices post-warmup
            post_idx = [i for i, t in enumerate(timestamps) if t >= WARMUP]
            if post_idx:
                post_lat = [latencies[i] for i in post_idx]
                post_grab = [grab_times[i] for i in post_idx]
                post_e2e = [e2e_times[i] for i in post_idx]
                post_frames = len(post_idx)
                post_elapsed = elapsed - WARMUP
                if post_elapsed <= 0:
                    post_elapsed = elapsed
                avg_fps_cap = post_frames / post_elapsed if post_elapsed > 0 else 0
                avg_lat = sum(post_lat) / len(post_lat) if post_lat else 0
                p95_lat = _percentile(post_lat, 95) if post_lat else 0
                avg_grab = sum(post_grab) / len(post_grab) if post_grab else 0
                p95_grab = _percentile(post_grab, 95) if post_grab else 0
                avg_e2e = sum(post_e2e) / len(post_e2e) if post_e2e else 0
                avg_det = sum(det_counts[i] for i in post_idx) / len(post_idx) if post_idx else 0
            else:
                # sin datos post-warmup (corrida corta), usar todo pero avisar
                avg_fps_cap = total_frames / elapsed if grab_times else 0
                avg_lat = sum(latencies) / len(latencies) if latencies else 0
                p95_lat = _percentile(latencies, 95) if latencies else 0
                avg_grab = sum(grab_times) / len(grab_times) if grab_times else 0
                p95_grab = _percentile(grab_times, 95) if grab_times else 0
                avg_e2e = sum(e2e_times) / len(e2e_times) if e2e_times else 0
                avg_det = sum(det_counts) / len(det_counts) if det_counts else 0
            e2e_fps = 1000.0 / avg_e2e if avg_e2e > 0 else 0

            typer.echo("")
            typer.echo("--- Resultados detector-bench ---")
            typer.echo(f"Frames: {total_frames} en {elapsed:.2f}s")
            if first_latency_ms is not None:
                typer.echo(f"Latencia primer frame (calentamiento): {first_latency_ms:.2f}ms")
            if post_idx:
                typer.echo(f"FPS captura (sin calentamiento 5s): {avg_fps_cap:.1f} (grab medio {avg_grab:.2f}ms p95 {p95_grab:.2f}ms)")
                typer.echo(f"Latencia inferencia (sin calentamiento 5s): avg {avg_lat:.2f}ms p95 {p95_lat:.2f}ms (última {detector.last_latency_ms:.2f}ms)")
                typer.echo(f"FPS e2e sin calentamiento: {e2e_fps:.1f} (avg e2e {avg_e2e:.2f}ms)")
                typer.echo(f"Detecciones promedio por frame (sin calentamiento): {avg_det:.2f}")
            else:
                typer.echo(f"FPS captura: {avg_fps_cap:.1f} (grab medio {avg_grab:.2f}ms p95 {p95_grab:.2f}ms) [sin descarte calentamiento: corrida <5s]")
                typer.echo(f"Latencia inferencia: avg {avg_lat:.2f}ms p95 {p95_lat:.2f}ms (última {detector.last_latency_ms:.2f}ms)")
                typer.echo(f"FPS e2e (captura+inferencia): {e2e_fps:.1f} (avg e2e {avg_e2e:.2f}ms)")
                typer.echo(f"Detecciones promedio por frame: {avg_det:.2f}")

            # Resumen detecciones (sobre todos los frames, incluyendo calentamiento para simplicidad)
            cnt0 = sum(1 for c in det_counts if c == 0)
            cnt1 = sum(1 for c in det_counts if c == 1)
            cnt2 = sum(1 for c in det_counts if c == 2)
            cnt3p = sum(1 for c in det_counts if c >= 3)
            mean_conf = sum(confidences) / len(confidences) if confidences else 0.0
            typer.echo("")
            typer.echo("--- Resumen detecciones ---")
            typer.echo(f"Frames con 0 detecciones: {cnt0}")
            typer.echo(f"Frames con 1 deteccion: {cnt1}")
            typer.echo(f"Frames con 2 detecciones: {cnt2}")
            typer.echo(f"Frames con 3+ detecciones: {cnt3p}")
            typer.echo(f"Confianza media: {mean_conf:.2f}")

            if save_dir is not None:
                # escribir resumen en archivo
                summary_lines = [
                    "--- Resultados detector-bench ---",
                    f"Frames: {total_frames} en {elapsed:.2f}s",
                ]
                if first_latency_ms is not None:
                    summary_lines.append(f"Latencia primer frame (calentamiento): {first_latency_ms:.2f}ms")
                if post_idx:
                    summary_lines.append(f"FPS captura (sin calentamiento 5s): {avg_fps_cap:.1f} (grab medio {avg_grab:.2f}ms p95 {p95_grab:.2f}ms)")
                    summary_lines.append(f"Latencia inferencia (sin calentamiento 5s): avg {avg_lat:.2f}ms p95 {p95_lat:.2f}ms (última {detector.last_latency_ms:.2f}ms)")
                    summary_lines.append(f"FPS e2e sin calentamiento: {e2e_fps:.1f} (avg e2e {avg_e2e:.2f}ms)")
                    summary_lines.append(f"Detecciones promedio por frame (sin calentamiento): {avg_det:.2f}")
                else:
                    summary_lines.append(f"FPS captura: {avg_fps_cap:.1f} (grab medio {avg_grab:.2f}ms p95 {p95_grab:.2f}ms) [sin descarte calentamiento: corrida <5s]")
                    summary_lines.append(f"Latencia inferencia: avg {avg_lat:.2f}ms p95 {p95_lat:.2f}ms (última {detector.last_latency_ms:.2f}ms)")
                    summary_lines.append(f"FPS e2e (captura+inferencia): {e2e_fps:.1f} (avg e2e {avg_e2e:.2f}ms)")
                    summary_lines.append(f"Detecciones promedio por frame: {avg_det:.2f}")
                summary_lines.append("")
                summary_lines.append("--- Resumen detecciones ---")
                summary_lines.append(f"Frames con 0 detecciones: {cnt0}")
                summary_lines.append(f"Frames con 1 deteccion: {cnt1}")
                summary_lines.append(f"Frames con 2 detecciones: {cnt2}")
                summary_lines.append(f"Frames con 3+ detecciones: {cnt3p}")
                summary_lines.append(f"Confianza media: {mean_conf:.2f}")
                summary_lines.append(f"Frames guardados con deteccion: {saved_det_count} /60")
                summary_lines.append(f"Frames guardados sin deteccion: {saved_empty_count} /10")
                try:
                    (Path(save_dir) / "resumen.txt").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
                    typer.echo(f"Resumen guardado en: {Path(save_dir) / 'resumen.txt'}")
                except Exception as exc:
                    typer.secho(f"No se pudo escribir resumen.txt: {exc}", fg=typer.colors.RED, err=True)

            if save_last is not None and last_vis is not None:
                try:
                    save_last.parent.mkdir(parents=True, exist_ok=True)
                    import cv2 as cv2s

                    ok = cv2s.imwrite(str(save_last), last_vis)
                    if ok:
                        typer.echo(f"Último frame guardado en: {save_last}")
                    else:
                        typer.secho(f"No se pudo guardar {save_last}", fg=typer.colors.RED, err=True)
                except Exception as exc:
                    typer.secho(f"Error al guardar {save_last}: {exc}", fg=typer.colors.RED, err=True)

    except typer.Exit:
        raise
    except KeyboardInterrupt:
        typer.echo("Interrumpido.")
    except Exception as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    finally:
        if emergency:
            try:
                emergency.stop()
            except Exception:
                pass


@app.command("preflight")
def preflight(
    config_path: Path = typer.Option(DEFAULT_CONFIG_PATH, "--config", "-c", help=CONFIG_OPTION_HELP),
    no_capture: bool = typer.Option(False, "--no-capture", help="No probar captura."),
    no_gsi: bool = typer.Option(False, "--no-gsi", help="No probar GSI."),
    weights: Path | None = typer.Option(None, "--weights", help="Ruta a modelo (opcional)."),
) -> None:
    """Chequeos antes de run/experiment."""
    cfg = _load(config_path)
    # deps opcionales capturadas, no fallar si no están
    cap = None
    gsi_srv = None
    if not no_capture:
        try:
            from cs2bot.capture.screen import ScreenCapture
            cap = ScreenCapture(cfg)
        except Exception as e:
            cap = None
            typer.secho(f"Aviso captura no disponible: {e}", fg=typer.colors.YELLOW)
    if not no_gsi:
        try:
            from cs2bot.gsi.server import GSIServer
            gsi_srv = GSIServer(cfg)
            gsi_srv.start()
        except Exception as e:
            gsi_srv = None
            typer.secho(f"Aviso GSI no disponible: {e}", fg=typer.colors.YELLOW)
    from cs2bot.preflight import run_preflight
    try:
        results = run_preflight(cfg, capture=cap, gsi_server=gsi_srv, weights_path=weights, no_capture=no_capture, no_gsi=no_gsi)
    finally:
        try:
            if gsi_srv: gsi_srv.stop()
        except Exception:
            pass
        try:
            if cap: cap.close()
        except Exception:
            pass
    header = f"{'Chequeo':<30} {'Estado':<10} {'Detalle'}"
    typer.echo(header)
    typer.echo("-"*len(header))
    fails=0
    for r in results:
        status=r["status"]
        col=typer.colors.GREEN if status=="OK" else (typer.colors.YELLOW if status=="ALERTA" else typer.colors.RED)
        typer.secho(f"{r['name']:<30} {status:<10} {r['detail']}" + (f" -> {r['action']}" if r['action'] else ""), fg=col)
        if status=="FALTA":
            fails+=1
    if fails:
        typer.secho(f"\n{fails} chequeo(s) FALTA - corregir antes de run", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)
    typer.secho("\nPreflight OK", fg=typer.colors.GREEN)


@app.command("session")
def session(
    config_path: Path = typer.Option(DEFAULT_CONFIG_PATH, "--config", "-c", help=CONFIG_OPTION_HELP),
    output_base: Path = typer.Option(Path("runs/sessions"), "--output-base", help="Carpeta base sesiones."),
    name: str = typer.Option("session", "--name", help="Nombre sesión."),
    seconds: float = typer.Option(120.0, "--seconds", min=0.0, help="Segundos corrida."),
    countdown: int = typer.Option(5, "--countdown", min=0, help="Cuenta regresiva segundos."),
    no_fire: bool = typer.Option(False, "--no-fire", help="No disparar."),
    force: bool = typer.Option(False, "--force", help="Ignorar preflight FALTA."),
) -> None:
    """Sesión completa: preflight + countdown + corrida + paste_me.txt (≤80 líneas). Nunca envía teclas ni escribe en carpeta del juego."""
    cfg = _load(config_path)

    from cs2bot.preflight import run_preflight as _run_pf

    results = _run_pf(cfg, no_capture=False, no_gsi=False)
    has_falta = any(r["status"] == "FALTA" for r in results)
    if has_falta and not force:
        header = f"{'Chequeo':<30} {'Estado':<10} {'Detalle'}"
        typer.echo(header)
        typer.echo("-" * len(header))
        for r in results:
            typer.secho(f"{r['name']:<30} {r['status']:<10} {r['detail']}", fg=typer.colors.RED if r["status"] == "FALTA" else typer.colors.YELLOW)
        typer.secho(f"\n{sum(1 for r in results if r['status']=='FALTA')} chequeo(s) FALTA - usar --force para ignorar", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)

    # countdown real (1s por tick, session no envía teclas)
    for i in range(countdown, 0, -1):
        typer.echo(f"Cuenta regresiva {i}s — enfocá CS2 (session no envía teclas)")
        time.sleep(1)

    from cs2bot.session import run_session as _run_sess

    try:
        out = _run_sess(
            cfg,
            output_base=output_base,
            name=name,
            seconds=seconds,
            countdown_s=0,
            preflight_fn=lambda c, focus_check=None: results,
            run_fn=None,
        )
    except SystemExit as e:
        raise
    except Exception as exc:
        typer.secho(f"Error sesión: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"Sesión creada: {out}")
    typer.echo(f"paste_me.txt: {out / 'paste_me.txt'} (≤80 líneas)")
    typer.echo("Preparación manual de la partida: ver README")


@app.command("sim-aim")
def sim_aim(
    seed: int = typer.Option(0, "--seed", help="Seed."),
    sweep: str = typer.Option("", "--sweep", help="Lista aim_gain ej 0.3,0.5,0.7"),
    output_dir: Path = typer.Option(Path("runs/sim"), "--output-dir", help="Carpeta salida."),
) -> None:
    """Simulación aim usando mismo código del agente."""
    from cs2bot.sim.aim_sim import run_sweep, FIXED_WARNING

    typer.echo(FIXED_WARNING)
    if sweep:
        gains = [float(x.strip()) for x in sweep.split(",") if x.strip()]
    else:
        gains = [0.3, 0.5, 0.7]
    md = run_sweep(gains, seed=seed, output_dir=output_dir)
    typer.echo(f"Tabla markdown: {md}")
    typer.echo(FIXED_WARNING)


@app.command("sim-patrol")
def sim_patrol(
    seed: int = typer.Option(0, "--seed", help="Seed."),
    seconds: int = typer.Option(120, "--seconds", help="Segundos simulados."),
    output_dir: Path = typer.Option(Path("runs/sim_patrol"), "--output-dir", help="Carpeta salida."),
) -> None:
    """Simulador 2D offline punto 6 — habitación/pasillo/obstáculo, cobertura solo simulador."""
    from cs2bot.sim.patrol_sim import run_simulation
    typer.echo("Simulador 2D offline (modo sin posición) — cobertura solo simulador")
    r = run_simulation(seed=seed, seconds=float(seconds), output_dir=output_dir)
    typer.echo(f"cobertura: {r['coverage_pct']:.1f}% ({r['visited']}/{r['reachable']})")
    typer.echo(f"atascos: {r['atascos']} tiempo máximo atascado: {r['max_stuck']:.2f}s")
    if r['turn_measured']:
        avg_m = sum(r['turn_measured'])/len(r['turn_measured'])
        typer.echo(f"giros medidos: {len(r['turn_measured'])} avg {avg_m:.1f}° (rango 90-180°)")
    else:
        typer.echo("giros medidos: 0")
    typer.echo(f"log: {output_dir / 'log.jsonl'} resumen: {output_dir / 'resumen.txt'} diagnostico: {output_dir / 'diagnostico.txt'}")


@app.command("autolabel")
def autolabel(
    images_dir: Path = typer.Option(..., "--images-dir", help="Carpeta imágenes."),
    weights: Path = typer.Option(Path("models/v1.pt"), "--weights", help="Pesos."),
    overwrite: bool = typer.Option(False, "--overwrite", help="Sobrescribir .txt existentes."),
    conf: float = typer.Option(0.45, "--conf", help="Umbral conf."),
) -> None:
    """Autolabel: genera .txt pseudo y revisar.txt, no pisa existentes salvo --overwrite."""
    from cs2bot.autolabel import autolabel as _al

    # dummy detector si no hay pesos
    def det_fn(img):
        return []

    res = _al(images_dir, detector_fn=det_fn, overwrite=overwrite, conf_thresh=conf)
    typer.echo(f"Generados: {res['generated']} revisar: {res['revisar']} -> {images_dir / 'revisar.txt'}")


@app.command("dataset-merge")
def dataset_merge(
    inputs: list[Path] = typer.Argument(..., help="Carpetas datasets origen."),
    output: Path = typer.Option(..., "--output", "-o", help="Carpeta salida."),
) -> None:
    """Merge datasets con prefijo por origen, sin tocar fuentes."""
    from cs2bot.vision.dataset_merge import merge_datasets

    res = merge_datasets(inputs, output)
    typer.echo(f"Merge total {res['total']} -> {output}")


def _get_foreground_title() -> str:
    """Obtiene título ventana en primer plano vía ctypes (igual que run)."""
    try:
        import ctypes
        user32 = ctypes.windll.user32  # type: ignore
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return ""
        buf = ctypes.create_unicode_buffer(512)
        user32.GetWindowTextW(hwnd, buf, 512)
        return buf.value or ""
    except Exception:
        return ""


def _wait_for_cs2_window(timeout: float = 90.0) -> str | None:
    """Espera hasta timeout a que foreground contenga counter-strike, imprime cada 5s."""
    start = time.monotonic()
    last_print = 0.0
    while time.monotonic() - start < timeout:
        title = _get_foreground_title()
        if "counter-strike" in title.lower():
            return title
        if time.monotonic() - last_print >= 5:
            typer.echo(f"Esperando CS2... ventana actual: '{title}'")
            last_print = time.monotonic()
        time.sleep(0.5)
    return None


@app.command("showpos-debug")
def showpos_debug(
    image: Path = typer.Option(..., "--image", help="PNG a debuggear"),
    out: Path = typer.Option(Path("runs/showpos_debug/out"), "--out", help="Carpeta salida"),
    template: Path | None = typer.Option(None, "--template", help="Ruta npz"),
) -> None:
    """Corre pipeline completo sobre PNG y guarda binarizada/lineas/celdas con logs textuales."""
    from cs2bot.vision.showpos import debug_showpos_image
    tpl = template if template else None
    debug_showpos_image(image, out, template_path=tpl)


@app.command("showpos-templates")
def showpos_templates(
    from_fixtures: bool = typer.Option(False, "--from-fixtures", help="Generar desde fixtures PNG+TXT"),
    dir: Path = typer.Option(Path("tests/fixtures/showpos_real"), "--dir", help="Carpeta fixtures"),
    out: Path = typer.Option(Path("models/showpos_glyphs.npz"), "--out", help="Salida npz"),
    yes: bool = typer.Option(False, "--yes", help="Sobrescribir sin preguntar"),
    font: Path | None = typer.Option(None, "--font", help="Fuente TTF monoespaciada fallback"),
    size: int = typer.Option(14, "--size", help="Tamano fuente fallback"),
) -> None:
    """Genera plantillas supervisadas desde fixtures PNG+TXT o fuente TTF."""
    from cs2bot.vision.showpos_templates import run_from_fixtures
    run_from_fixtures(dir, out, yes, font, size)


@app.command("showpos-learn")
def showpos_learn(
    template_path: Path | None = typer.Option(None, "--template", help="Ruta npz plantillas (default config showpos.template_path)"),
    duration: int = typer.Option(20, "--duration", help="Segundos de captura"),
    wait_s: float = typer.Option(90.0, "--wait-s", help="Segundos esperando ventana CS2"),
) -> None:
    """Interactivo 20s countdown 6s ~5Hz, segmenta, agrupa por distancia, PNG contacto numerado runs/showpos/, prompt utf-8 por grupo, guarda models/showpos_glyphs.npz, confirma sobrescritura, lista faltantes.

    Guarda siempre primer ROI crudo en runs/showpos/raw_first.png.
    Si no extrae glifos, guarda binarizada/lineas del primer frame y no persiste char_step.
    """
    cfg = load_config()
    tpl_path = Path(template_path) if template_path else PROJECT_ROOT / cfg.showpos.template_path
    # verificar ventana CS2 (hasta wait_s)
    fg = _wait_for_cs2_window(wait_s)
    if fg is None:
        typer.secho(f"Ventana no es CS2 (timeout {wait_s:g}s), título actual: '{_get_foreground_title()}'", fg=typer.colors.RED, err=True)
        raise typer.Exit(1)
    if tpl_path.exists():
        ans = typer.confirm(f"Plantillas {tpl_path} existe, ¿sobrescribir?", default=False)
        if not ans:
            typer.echo("Cancelado.")
            raise typer.Exit(0)
    typer.echo(f"Ventana en primer plano: '{_get_foreground_title()}'")
    typer.echo("showpos-learn: en 6s capturará el ROI ~5 Hz mientras caminás y girás. ¡Enfocá CS2 con cl_showpos 1!")
    for i in range(6, 0, -1):
        typer.echo(f"  {i}...")
        time.sleep(1)
    cur_title = _get_foreground_title()
    typer.echo(f"Título al capturar: '{cur_title}'")
    if "counter-strike" not in cur_title.lower():
        typer.secho(f"Abortado: ventana no es CS2 '{cur_title}' - no se escribe nada", fg=typer.colors.RED, err=True)
        raise typer.Exit(1)
    # captura
    from cs2bot.capture.screen import ScreenCapture
    cap = ScreenCapture(cfg)
    frames: list[np.ndarray] = []
    t_end = time.monotonic() + float(duration)
    hz = 5.0
    interval = 1.0 / hz
    try:
        while time.monotonic() < t_end:
            t0 = time.monotonic()
            try:
                roi = cap.grab_roi(cfg.showpos.roi)  # type: ignore[attr-defined]
                frames.append(roi)
            except Exception as e:
                typer.echo(f"grab_roi error: {e}", err=True)
            dt = time.monotonic() - t0
            sleep_for = interval - dt
            if sleep_for > 0:
                time.sleep(sleep_for)
    finally:
        try:
            cap.close()
        except Exception:
            pass
    if not frames:
        typer.echo("Sin frames capturados.", err=True)
        raise typer.Exit(1)
    typer.echo(f"Capturados {len(frames)} frames.")
    # guardar siempre primer ROI crudo en runs/showpos/raw_first.png
    try:
        out_dir_raw = PROJECT_ROOT / cfg.experiment.output_dir / "showpos"
        out_dir_raw.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_dir_raw / "raw_first.png"), frames[0])
        print(f"Guardado raw_first.png {frames[0].shape}")
    except Exception as e:
        typer.echo(f"No se pudo guardar raw_first: {e}", err=True)
    # segmentación básica: binarizar y extraer celdas
    from cs2bot.vision.showpos import _binarize_roi, _find_text_lines, estimate_char_step, _normalize_glyph, TEMPLATE_H, TEMPLATE_W, CHARSET, DEFAULT_TEMPLATE_PATH, _binarize_roi_with_info, _find_text_lines_with_info, estimate_char_step_float
    import cv2
    # estimar char_step por autocorrelación sobre primer frame bueno
    char_step_est = 16
    char_step_est_f = 16.0
    try:
        bin0, meth, info = _binarize_roi_with_info(frames[0])
        char_step_est_f, _ = estimate_char_step_float(bin0)
        char_step_est = int(round(char_step_est_f))
        print(f"char_step estimado {char_step_est_f:.2f} redondeado {char_step_est} método={meth} pct={info.get('pct',0):.2f}%")
    except Exception:
        pass
    typer.echo(f"char_step estimado {char_step_est_f:.2f} (redondeado {char_step_est})")
    # extraer glifos: para cada frame, encontrar líneas, cortar celdas con contenido
    all_glyphs: list[np.ndarray] = []
    for bgr in frames:
        try:
            bin_img = _binarize_roi(bgr)
            lines = _find_text_lines(bin_img)
            for y0, y1 in lines:
                line_bin = bin_img[y0:y1, :]
                x_cut = 5 * char_step_est
                if line_bin.shape[1] > x_cut + 3 * char_step_est:
                    line_bin = line_bin[:, x_cut:]
                w = line_bin.shape[1]
                n_cells = w // char_step_est
                for i in range(n_cells):
                    x0 = i * char_step_est
                    cell = line_bin[:, x0:x0+char_step_est]
                    if cell.size == 0:
                        continue
                    # filtrar vacías
                    if int(np.count_nonzero(cell > 127)) < 3:
                        continue
                    # normalizar a TEMPLATE
                    norm = _normalize_glyph(cell, TEMPLATE_H, TEMPLATE_W)
                    all_glyphs.append(norm)
        except Exception:
            continue
    if not all_glyphs:
        typer.echo("No se extrajeron glifos.", err=True)
        # guardar binarizada y lineas del primer frame + cifras punto1
        try:
            bin0, meth, info = _binarize_roi_with_info(frames[0])
            cv2.imwrite(str(out_dir_raw / "binarizada.png"), bin0)
            lines, linfo = _find_text_lines_with_info(bin0)
            vis = frames[0].copy()
            for y0,y1 in lines:
                cv2.rectangle(vis, (0,y0), (vis.shape[1]-1,y1), (0,255,0),1)
            cv2.imwrite(str(out_dir_raw / "lineas.png"), vis)
            print(f"Binarización: método={meth} pct={info.get('pct',0):.2f}%")
            print(f"Líneas: {lines} thr={linfo.get('thr',0):.1f}")
            print(f"char_step: {char_step_est_f:.2f}")
            print(f"Guardado binarizada.png y lineas.png en {out_dir_raw} (no se persiste char_step)")
        except Exception as e:
            typer.echo(f"Error guardando debug: {e}", err=True)
        raise typer.Exit(1)
    # agrupar por distancia euclídea normalizada (simple)
    # calcular dist entre glifos aplanados
    glyphs_arr = [g.flatten().astype(np.float32) / 255.0 for g in all_glyphs]
    groups: list[list[int]] = []
    group_reps: list[np.ndarray] = []
    thresh = 0.25
    for idx, g in enumerate(glyphs_arr):
        assigned = False
        for gi, rep in enumerate(group_reps):
            dist = float(np.linalg.norm(g - rep))
            if dist < thresh:
                groups[gi].append(idx)
                assigned = True
                break
        if not assigned:
            groups.append([idx])
            group_reps.append(g)
    typer.echo(f"Grupos {len(groups)} de {len(all_glyphs)} glifos.")
    # contacto PNG numerado
    out_dir = PROJECT_ROOT / cfg.experiment.output_dir / "showpos"
    out_dir.mkdir(parents=True, exist_ok=True)
    # crear hoja contacto
    cols = 10
    rows = (len(groups) + cols - 1) // cols
    if rows == 0:
        rows = 1
    cell_h, cell_w = TEMPLATE_H + 10, TEMPLATE_W + 10
    sheet_h = rows * cell_h + 20
    sheet_w = cols * cell_w + 20
    sheet = np.ones((sheet_h, sheet_w, 3), dtype=np.uint8) * 30
    for gi, gidxs in enumerate(groups):
        r = gi // cols
        c = gi % cols
        y0 = 10 + r * cell_h
        x0 = 10 + c * cell_w
        # usar representante
        rep_idx = groups[gi][0]
        glyph = all_glyphs[rep_idx]
        # glyph es 0/255
        glyph_bgr = cv2.cvtColor(glyph, cv2.COLOR_GRAY2BGR)
        sheet[y0:y0+TEMPLATE_H, x0:x0+TEMPLATE_W] = glyph_bgr
        cv2.putText(sheet, str(gi), (x0, y0 + TEMPLATE_H + 8), cv2.FONT_HERSHEY_PLAIN, 0.7, (255, 255, 255), 1)
    contact_path = out_dir / f"contact_sheet_{int(time.time())}.png"
    cv2.imwrite(str(contact_path), sheet)
    typer.echo(f"Contacto {contact_path}")
    # prompt por grupo utf-8
    import pathlib
    templates: dict[str, list[np.ndarray]] = {}
    for gi in range(len(groups)):
        # mostrar grupo
        typer.echo(f"Grupo {gi} ({len(groups[gi])} ej) -> caracter? (Enter/? descarta)")
        try:
            ans = input(f"[{gi}] caracter: ").strip()
        except Exception:
            ans = ""
        # utf-8
        if not ans or ans == "?" or ans.lower() == "s":
            continue
        ch = ans[0]
        # normalizar
        rep_idx = groups[gi][0]
        glyph = all_glyphs[rep_idx]
        if ch not in templates:
            templates[ch] = []
        templates[ch].append(glyph)
    if not templates:
        typer.echo("Sin etiquetas, no se guardó.", err=True)
        raise typer.Exit(0)
    # promediar por char
    chars = []
    tpls = []
    for ch, glyphs in templates.items():
        # promedio simple -> binarizar
        avg = np.mean(np.stack(glyphs, axis=0).astype(np.float32), axis=0)
        _, bin_avg = cv2.threshold(avg.astype(np.uint8), 127, 255, cv2.THRESH_BINARY)
        chars.append(ch)
        tpls.append(bin_avg)
    # asegurar CHARSET completitud: listar faltantes
    missing = [c for c in CHARSET if c not in chars and c != " "]
    if missing:
        typer.echo(f"Faltan: {missing} (recomendado capturar más)")
    # incluir espacio
    if " " not in chars:
        chars.append(" ")
        tpls.append(np.zeros((TEMPLATE_H, TEMPLATE_W), dtype=np.uint8))
    chars_arr = np.array(chars, dtype=object)
    tarr = np.stack(tpls, axis=0)
    tpl_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(tpl_path), chars=chars_arr, templates=tarr, char_w=TEMPLATE_W, char_h=TEMPLATE_H, char_step=char_step_est)
    typer.echo(f"Guardado {tpl_path} {len(chars)} glifos char_step={char_step_est}")
    # actualizar config char_step
    try:
        cfg_path = Path(cfg.experiment.output_dir).parent / "config" / "config.yaml" if False else PROJECT_ROOT / "config" / "config.yaml"
        # buscar config real
        cfg_path = DEFAULT_CONFIG_PATH
        data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if "showpos" not in data:
            data["showpos"] = {}
        data["showpos"]["char_step"] = int(char_step_est)
        cfg_path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
        typer.echo(f"Config actualizado {cfg_path} showpos.char_step={char_step_est}")
    except Exception as e:
        typer.echo(f"No se pudo actualizar config: {e}", err=True)


@app.command("showpos-probe")
def showpos_probe(
    template_path: Path | None = typer.Option(None, "--template", help="Ruta npz plantillas"),
    seconds: int = typer.Option(15, "--seconds", help="Segundos"),
    wait_s: float = typer.Option(90.0, "--wait-s", help="Segundos esperando ventana CS2"),
) -> None:
    """Lee showpos a showpos_hz e imprime líneas, guarda PNGs de válidas/inválidas. No envía teclas."""
    cfg = load_config()
    tpl_path = Path(template_path) if template_path else PROJECT_ROOT / cfg.showpos.template_path
    if not tpl_path.exists():
        typer.secho(f"Falta plantillas {tpl_path}. Generá con: python -m cs2bot.main showpos-learn", fg=typer.colors.RED, err=True)
        raise typer.Exit(1)
    fg = _wait_for_cs2_window(wait_s)
    if fg is None:
        typer.secho(f"Ventana no es CS2 (timeout {wait_s:g}s) título: '{_get_foreground_title()}'", fg=typer.colors.RED, err=True)
        raise typer.Exit(1)
    typer.echo(f"Ventana en primer plano: '{_get_foreground_title()}'")
    typer.echo("showpos-probe: en 6s leerá a showpos_hz. ¡Enfocá CS2 con cl_showpos 1! No envía teclas/mouse.")
    for i in range(6, 0, -1):
        typer.echo(f"  {i}...")
        time.sleep(1)
    cur_title = _get_foreground_title()
    typer.echo(f"Título al capturar: '{cur_title}'")
    if "counter-strike" not in cur_title.lower():
        typer.secho(f"Abortado: ventana no es CS2 '{cur_title}' - no se escribe nada", fg=typer.colors.RED, err=True)
        raise typer.Exit(1)
    from cs2bot.vision.showpos import ShowposReader
    from cs2bot.capture.screen import ScreenCapture
    reader = ShowposReader(template_path=tpl_path, char_step=cfg.showpos.char_step)
    cap = ScreenCapture(cfg)
    # guardar siempre primer ROI crudo
    try:
        roi0 = cap.grab_roi(cfg.showpos.roi)
        out_probe_raw = PROJECT_ROOT / cfg.experiment.output_dir / "showpos" / "raw_first.png"
        out_probe_raw.parent.mkdir(parents=True, exist_ok=True)
        import cv2 as _cv2
        _cv2.imwrite(str(out_probe_raw), roi0)
        print(f"Guardado raw_first.png {roi0.shape}")
    except Exception as e:
        typer.echo(f"raw_first error: {e}", err=True)
    t_end = time.monotonic() + float(seconds)
    hz = float(cfg.showpos.hz)
    interval = 1.0 / hz if hz > 0 else 0.2
    valid_n = 0
    total = 0
    confs: list[float] = []
    invalid_saves: list[tuple[np.ndarray, str]] = []
    valid_saves: list[tuple[np.ndarray, str]] = []
    typer.echo("t x y z pitch yaw vel confidence valid")
    try:
        while time.monotonic() < t_end:
            t0 = time.monotonic()
            try:
                roi = cap.grab_roi(cfg.showpos.roi)
            except Exception as e:
                typer.echo(f"grab_roi error {e}", err=True)
                time.sleep(interval)
                continue
            r = reader.read(roi, t_monotonic=t0)
            total += 1
            confs.append(float(r.confidence))
            if r.valid:
                valid_n += 1
            # imprimir
            x = f"{r.x:.2f}" if r.x is not None else "null"
            y = f"{r.y:.2f}" if r.y is not None else "null"
            z = f"{r.z:.2f}" if r.z is not None else "null"
            pit = f"{r.pitch:.2f}" if r.pitch is not None else "null"
            yaw = f"{r.yaw:.2f}" if r.yaw is not None else "null"
            vel = f"{r.vel:.2f}" if r.vel is not None else "null"
            typer.echo(f"{t0:.2f} {x} {y} {z} {pit} {yaw} {vel} {r.confidence:.2f} {r.valid}")
            # guardar PNGs (hasta 10 inválidas +5 válidas)
            if not r.valid and len(invalid_saves) < 10:
                invalid_saves.append((roi.copy(), f"{r.confidence:.2f} valid={r.valid} {r.raw_text[:40]}"))
            elif r.valid and len(valid_saves) < 5:
                valid_saves.append((roi.copy(), f"{r.confidence:.2f} {r.raw_text[:40]}"))
            dt = time.monotonic() - t0
            sleep_for = interval - dt
            if sleep_for > 0:
                time.sleep(sleep_for)
    finally:
        try:
            cap.close()
        except Exception:
            pass
    pct = (valid_n / total * 100) if total else 0
    typer.echo(f"Validas {valid_n}/{total} {pct:.1f}%")
    if confs:
        typer.echo(f"Conf rango {min(confs):.2f}-{max(confs):.2f}")
    # guardar PNGs
    out_dir = PROJECT_ROOT / cfg.experiment.output_dir / "showpos"
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, (img, txt) in enumerate(invalid_saves):
        p = out_dir / f"probe_invalid_{i}_{int(time.time())}.png"
        try:
            cv2.putText(img, txt, (5, 15), cv2.FONT_HERSHEY_PLAIN, 0.8, (0, 0, 255), 1)
            cv2.imwrite(str(p), img)
        except Exception:
            pass
    for i, (img, txt) in enumerate(valid_saves):
        p = out_dir / f"probe_valid_{i}_{int(time.time())}.png"
        try:
            cv2.putText(img, txt, (5, 15), cv2.FONT_HERSHEY_PLAIN, 0.8, (0, 255, 0), 1)
            cv2.imwrite(str(p), img)
        except Exception:
            pass
    typer.echo(f"PNGs en {out_dir}")



@app.command("getpos-probe")
def getpos_probe(
    seconds: float = typer.Option(20.0, "--seconds", help="Segundos a escuchar (no presiona teclas)"),
    config_path: Path = typer.Option(DEFAULT_CONFIG_PATH, "--config", "-c", help=CONFIG_OPTION_HELP),
    do_log: bool = typer.Option(False, "--log", help="Usar console.log real"),
    delay: bool = typer.Option(False, "--delay", help="Mostrar delay aparente console.log ~1s"),
) -> None:
    """Escucha getpos sin presionar teclas."""
    cfg = _load(config_path)
    from cs2bot.vision.getpos import GetposReader, GetposTracker, resolve_getpos_log_path
    import time as _t
    log_path_cfg = getattr(cfg.getpos, "log_path", "") or ""
    if log_path_cfg:
        gp_path = Path(log_path_cfg)
    else:
        try:
            gp_path = resolve_getpos_log_path("")
        except Exception as e:
            typer.secho(f"autodetect fallo: {e}", fg=typer.colors.RED, err=True)
            raise typer.Exit(1) from e
    typer.echo(f"getpos-probe {seconds}s en {gp_path} (no presiona teclas)")
    reader = GetposReader(log_path=gp_path)
    tracker = GetposTracker(max_speed=getattr(cfg.getpos, "max_speed", 350.0), max_age_s=getattr(cfg.getpos, "max_age_s", 2.0))
    t_end = _t.monotonic() + float(seconds)
    poll_hz = float(getattr(cfg.getpos, "poll_hz", 20.0))
    interval = 1.0 / poll_hz if poll_hz > 0 else 0.05
    total = 0
    prev_t = None
    dts: list[float] = []
    typer.echo("t line -> (x,y,z) yaw valid age off dt")
    while _t.monotonic() < t_end:
        now = _t.monotonic()
        r = reader.read()
        if r is not None:
            total += 1
            cur_off = getattr(r, "_offset_end", reader.last_offset)
            dt = (r.t_first_seen - prev_t) if prev_t is not None else 0.0
            if prev_t is not None:
                dts.append(dt)
            prev_t = r.t_first_seen
            st = tracker.update(r, now)
            dstr = f" delay={now - r.t_first_seen:.3f}s" if delay else ""
            typer.echo(f"{now:.2f} {r.line_raw} -> ({r.x:.1f},{r.y:.1f},{r.z:.1f}) yaw={r.yaw:.1f} valid={st.pos_valid} age={st.pos_age_s:.2f} off={cur_off} dt={dt:.3f}s{dstr}")
        else:
            tracker.update(None, now)
        _t.sleep(interval)
    hz_eff = total / seconds if seconds > 0 else 0
    dt_avg = sum(dts)/len(dts) if dts else 0.0
    typer.echo(f"leidas={total} Hz efectivo={hz_eff:.2f} dt promedio={dt_avg:.3f}s descartadas por edad {tracker.discarded_old} (no presiono teclas)")

def main() -> None:
    """Punto de entrada de la CLI."""
    setup_logging()
    app()


if __name__ == "__main__":
    main()
