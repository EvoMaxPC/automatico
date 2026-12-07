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


@app.command()
def run(
    config_path: Path = typer.Option(
        DEFAULT_CONFIG_PATH,
        "--config",
        "-c",
        help=CONFIG_OPTION_HELP,
    ),
) -> None:
    """Inicia el agente (todavía no implementado)."""
    cfg = _load(config_path)

    try:
        assert_safe_environment(cfg)
    except SafetyError as exc:
        typer.secho(f"FALLO DE SEGURIDAD: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    logger.info("Chequeos de seguridad OK.")
    typer.echo("Aún no implementado")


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
) -> None:
    """Secuencia corta de entrada para validar el controlador."""
    cfg = _load(config_path)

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

    def _run_sequence(ctrl):  # type: ignore[no-untyped-def]
        typer.echo("1/5: caminar adelante 0.3s (w)...")
        ctrl.hold("w", 0.3)
        typer.echo("   -> w hecho")
        typer.echo("2/5: mover mouse 60px derecha en pasos...")
        for _ in range(3):
            ctrl.mouse_move(20, 0)
            try:
                ctrl.pause(0.02)
            except EmergencyStopError:
                raise
        typer.echo("   -> 60px derecha")
        typer.echo("3/5: mover mouse 60px izquierda en pasos...")
        for _ in range(3):
            ctrl.mouse_move(-20, 0)
            try:
                ctrl.pause(0.02)
            except EmergencyStopError:
                raise
        typer.echo("   -> 60px izquierda")
        typer.echo("4/5: salto (space)...")
        ctrl.tap("space", 0.05)
        typer.echo("   -> salto hecho")
        typer.echo("5/5: agacharse 0.3s (ctrl)...")
        ctrl.hold("ctrl", 0.3)
        typer.echo("   -> agachado")
        typer.echo("6/6: click izquierdo...")
        ctrl.click("left", 0.05)
        typer.echo("   -> click hecho")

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

    launch_opts = render_launch_options(cfg)

    typer.echo(f"Preset: {preset}  mapa: {settings.map_name}  bots: {settings.bots}  dificultad: {settings.difficulty}")
    typer.echo(f"Archivos generados:")
    typer.echo(f"  - {pre_path}")
    typer.echo(f"  - {match_path}")
    typer.echo("")
    typer.echo("Pasos para usarlos (el proyecto nunca escribe en la carpeta del juego):")
    typer.echo("  1. Copiá ambos .cfg a mano a:")
    typer.echo("     <Steam>/steamapps/common/Counter-Strike Global Offensive/game/csgo/cfg/")
    typer.echo("     (en CS2 la carpeta sigue llamándose 'csgo').")
    typer.echo("  2. Lanzá CS2 con:")
    typer.echo(f"     {launch_opts}")
    typer.echo("     (siempre incluye -insecure; el proyecto nunca lanza el juego)")
    typer.echo("  3. En la consola del menú principal (~), ejecutá:")
    typer.echo(f"     exec cs2bot_pre")
    typer.echo(f"     map {settings.map_name}")
    typer.echo("  4. Al cargar el mapa, en la consola ejecutá:")
    typer.echo("     exec cs2bot_match")
    typer.echo("  5. Opcional, en otra terminal:")
    typer.echo("     python -m cs2bot.main gsi-listen --record")
    typer.echo("")
    typer.secho(
        "Nota: CS2 debe lanzarse con -insecure en un servidor local offline contra bots. "
        "Nunca usar en matchmaking.",
        fg=typer.colors.YELLOW,
    )
    typer.echo("Nota: los cvars de CS2 cambian entre actualizaciones. 'Unknown command' es inofensivo, pero reportalo.")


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


def main() -> None:
    """Punto de entrada de la CLI."""
    setup_logging()
    app()


if __name__ == "__main__":
    main()
