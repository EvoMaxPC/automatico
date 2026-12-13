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


def resolve_game_cfg_dir(cfg: AppConfig | None = None, registry_reader=None, fallback_candidates=None) -> Path:
    """Resuelve <Steam>/.../game/csgo/cfg desde config o registro Windows. Inyectable para tests."""
    # 1) si config tiene game.install_path, usarlo
    try:
        if cfg is not None and hasattr(cfg.game, "install_path"):
            p = getattr(cfg.game, "install_path", None)
            if p:
                cand = Path(p) / "game" / "csgo" / "cfg"
                return cand
    except Exception:
        pass
    # 2) registro Windows (inyectable)
    if registry_reader is not None:
        try:
            steam_path = registry_reader()
            if steam_path:
                return Path(steam_path) / "steamapps" / "common" / "Counter-Strike Global Offensive" / "game" / "csgo" / "cfg"
        except Exception:
            pass
        # si registry_reader inyectado y falla/vacío, no usar fallback por defecto si fallback_candidates explícitamente vacío
        if fallback_candidates is not None:
            if not fallback_candidates:
                # explícitamente vacío -> no encontrar
                raise FileNotFoundError(f"No se pudo resolver carpeta cfg del juego, buscada: {fallback_candidates or 'no candidatos'}")
            for cand in fallback_candidates:
                return Path(cand)
        # si fallback no especificado, caer a raise
        raise FileNotFoundError("No se pudo resolver carpeta cfg del juego, buscada: registry vacío y sin fallback")
    import sys
    if sys.platform == "win32":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam") as key:
                steam_path, _ = winreg.QueryValueEx(key, "SteamPath")
                if steam_path:
                    return Path(steam_path) / "steamapps" / "common" / "Counter-Strike Global Offensive" / "game" / "csgo" / "cfg"
        except Exception:
            pass
        # fallback inyectable o por defecto
        if fallback_candidates is not None:
            if not fallback_candidates:
                raise FileNotFoundError("No se pudo resolver carpeta cfg del juego, buscada: sin candidatos fallback")
            for cand in fallback_candidates:
                return Path(cand)
        fallback = Path(r"C:\Program Files (x86)\Steam") / "steamapps" / "common" / "Counter-Strike Global Offensive" / "game" / "csgo" / "cfg"
        return fallback
    # Linux: fallback para tests muestra ruta buscada (también inyectable)
    if fallback_candidates is not None:
        if not fallback_candidates:
            raise FileNotFoundError("No se pudo resolver carpeta cfg del juego, buscada: sin candidatos fallback")
        for cand in fallback_candidates:
            return Path(cand)
    return Path(r"C:\Program Files (x86)\Steam") / "steamapps" / "common" / "Counter-Strike Global Offensive" / "game" / "csgo" / "cfg"


def deploy_match_cfgs_to_game(pre_path: Path, match_path: Path, cfg: AppConfig | None = None) -> tuple[Path, Path]:
    """Copia los cfg generados a la carpeta del juego. Solo escribe ahí, nunca en otra parte."""
    game_cfg_dir = resolve_game_cfg_dir(cfg)
    if not game_cfg_dir.exists():
        raise FileNotFoundError(f"No se pudo resolver carpeta cfg del juego, buscada: {game_cfg_dir} -- verificá SteamPath y que CS2 esté instalado")
    # nunca escribir en steamapps excepto este destino explícito; validar que es exactamente cfg
    # copiar
    import shutil
    dest_pre = game_cfg_dir / PRE_CFG_FILENAME
    dest_match = game_cfg_dir / MATCH_CFG_FILENAME
    shutil.copy2(pre_path, dest_pre)
    shutil.copy2(match_path, dest_match)
    return dest_pre, dest_match


def render_launch_options(config: AppConfig, windowed: bool = True) -> str:
    """Devuelve las launch options recomendadas.

    El juego debe ocupar todo el monitor porque la captura toma el monitor
    completo; por eso no se sugiere -w/-h.
    Con -condebug se genera console.log para getpos.
    """
    parts = ["-insecure", "-novid", "-console", "-condebug"]
    if windowed:
        parts.extend(["-windowed", "-noborder"])
    return " ".join(parts)
