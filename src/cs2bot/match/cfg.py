"""Generación de los .cfg de partida contra bots."""

from __future__ import annotations

from pathlib import Path

from cs2bot.config import PROJECT_ROOT, AppConfig
from cs2bot.match.settings import MatchSettings
from cs2bot.safety import assert_not_steamapps

# Nombres de archivos
PRE_CFG_FILENAME = "cs2bot_pre.cfg"
MATCH_CFG_FILENAME = "cs2bot_match.cfg"


def render_pre_cfg(settings: MatchSettings) -> str:
    """Genera cs2bot_pre.cfg (se ejecuta antes de cargar el mapa)."""
    lines: list[str] = []
    lines.append("// cs2bot_pre.cfg - generado automaticamente, no editar a mano")
    lines.append("// Se ejecuta ANTES de cargar el mapa: fija modo de juego y red")
    lines.append("sv_lan 1")
    if settings.preset == "dm":
        lines.append("game_type 1")
        lines.append("game_mode 2")
    else:  # comp y duel
        lines.append("game_type 0")
        lines.append("game_mode 1")
    lines.append("sv_cheats 1" if settings.cheats else "sv_cheats 0")
    lines.append("")
    return "\n".join(lines)


def render_match_cfg(settings: MatchSettings) -> str:
    """Genera cs2bot_match.cfg (se ejecuta dentro del mapa), con comentarios en español."""
    lines: list[str] = []
    lines.append("// cs2bot_match.cfg - generado automaticamente, no editar a mano")
    lines.append("// Se ejecuta DENTRO del mapa: configura bots y reglas de la partida")
    lines.append("")
    # Bots
    lines.append("// Bots")
    lines.append("bot_kick")
    lines.append(f"bot_difficulty {settings.difficulty}")
    lines.append(f"bot_quota {settings.bots}")
    lines.append("bot_quota_mode normal")
    lines.append("")
    # Balanceo
    lines.append("// Balanceo de equipos desactivado")
    lines.append("mp_autoteambalance 0")
    lines.append("mp_limitteams 0")
    lines.append("")
    # Tiempos
    lines.append("// Tiempos de ronda y congelamiento")
    lines.append(f"mp_freezetime {settings.freezetime}")
    lines.append("mp_roundtime 60")
    lines.append("mp_roundtime_defuse 60")
    lines.append("mp_roundtime_hostage 60")
    lines.append("mp_timelimit 0")
    lines.append("mp_maxrounds 0")
    lines.append("mp_ignore_round_win_conditions 1")
    # Warmup
    lines.append("")
    lines.append("// Calentamiento")
    if settings.warmup:
        lines.append("mp_warmuptime 30")
    else:
        lines.append("mp_warmuptime 0")
    lines.append("")
    # Deathmatch respawn
    if settings.preset == "dm":
        lines.append("// Deathmatch con respawn")
        lines.append("mp_respawn_immunitytime 0")
        lines.append("")
    # Cheats solo para pruebas
    if settings.cheats:
        lines.append("// Solo para pruebas con cheats activados")
        lines.append("mp_buy_anywhere 1")
        lines.append("mp_startmoney 16000")
        lines.append("")
    # A6: getpos bind y sv_cheats 1 (servidor local -insecure)
    lines.append('bind f6 "getpos"')
    lines.append("sv_cheats 1")
    lines.append("")
    lines.append('echo "cs2bot: configuracion aplicada"')
    lines.append("")
    return "\n".join(lines)


def write_match_cfgs(
    settings: MatchSettings, output_dir: Path | None = None
) -> tuple[Path, Path]:
    """Escribe cs2bot_pre.cfg y cs2bot_match.cfg y devuelve sus rutas."""
    # Importar config para default: necesitamos experiment.output_dir
    # Si no se pasa output_dir, usar <experiment.output_dir>/match
    # Para no hardcodear "runs", leemos el config default
    from cs2bot.config import load_config

    if output_dir is None:
        cfg = load_config()
        target = PROJECT_ROOT / cfg.experiment.output_dir / "match"
    else:
        target = Path(output_dir)

    assert_not_steamapps(target)

    target.mkdir(parents=True, exist_ok=True)
    pre_path = target / PRE_CFG_FILENAME
    match_path = target / MATCH_CFG_FILENAME

    # Usar write_bytes con utf-8 y \\n para evitar CRLF en Windows
    pre_path.write_bytes(render_pre_cfg(settings).encode("utf-8"))
    match_path.write_bytes(render_match_cfg(settings).encode("utf-8"))

    return pre_path, match_path


def render_launch_options(config: AppConfig, windowed: bool = True) -> str:
    """Devuelve las launch options recomendadas.

    El juego debe ocupar todo el monitor porque la captura toma el monitor
    completo; por eso no se sugiere -w/-h.
    """
    parts = ["-insecure", "-novid", "-console"]
    if windowed:
        parts.extend(["-windowed", "-noborder"])
    return " ".join(parts)
