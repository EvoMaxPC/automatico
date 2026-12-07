"""CLI del experimento cs2bot."""

from __future__ import annotations

import logging
import platform
import signal
import threading
import time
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



def main() -> None:
    """Punto de entrada de la CLI."""
    setup_logging()
    app()


if __name__ == "__main__":
    main()
