"""Comando session (BLOQUE F)."""
from pathlib import Path
import typer
from cs2bot.config import load_config
from cs2bot.session import run_session

def session_cmd(output_base: Path = Path("runs/sessions"), name: str = "session"):
    cfg=load_config()
    out=run_session(cfg, output_base, name)
    typer.echo(f"Sesión creada: {out}")
