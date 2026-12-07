"""CLI del experimento cs2bot."""

from __future__ import annotations

import logging
import platform
from pathlib import Path

import typer

from cs2bot import __version__
from cs2bot.config import DEFAULT_CONFIG_PATH, AppConfig, ConfigError, load_config
from cs2bot.logging_setup import setup_logging
from cs2bot.safety import SafetyError, assert_safe_environment, cs2_has_insecure_flag, is_cs2_running

app = typer.Typer(
    add_completion=False,
    help="Agente de investigación para CS2 en un servidor local offline.",
)

logger = logging.getLogger(__name__)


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
        help="Ruta al archivo config.yaml.",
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
        help="Ruta al archivo config.yaml.",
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


def main() -> None:
    """Punto de entrada de la CLI."""
    setup_logging()
    app()


if __name__ == "__main__":
    main()
