"""Tests de generación de .cfg de partida."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from cs2bot.config import load_config
from cs2bot.main import app
from cs2bot.match.cfg import render_launch_options, render_match_cfg, render_pre_cfg, write_match_cfgs
from cs2bot.match.settings import build_settings

runner = CliRunner()


def test_pre_cfg_dm() -> None:
    s = build_settings("dm")
    txt = render_pre_cfg(s)
    assert "sv_lan 1" in txt
    assert "game_type 1" in txt
    assert "game_mode 2" in txt
    assert "sv_cheats 0" in txt
    assert "sv_lan 0" not in txt
    assert "connect" not in txt.lower()
    assert "matchmaking" not in txt.lower()


def test_pre_cfg_comp_and_duel() -> None:
    for preset in ("comp", "duel"):
        s = build_settings(preset)
        txt = render_pre_cfg(s)
        assert "game_type 0" in txt
        assert "game_mode 1" in txt
        assert "sv_lan 1" in txt


def test_pre_cfg_cheats() -> None:
    s = build_settings("dm", cheats=True)
    txt = render_pre_cfg(s)
    assert "sv_cheats 1" in txt
    s2 = build_settings("dm", cheats=False)
    assert "sv_cheats 0" in render_pre_cfg(s2)


def test_match_cfg_basic() -> None:
    s = build_settings("dm")
    txt = render_match_cfg(s)
    assert "bot_kick" in txt
    assert "bot_difficulty 1" in txt
    assert f"bot_quota {s.bots}" in txt
    assert "bot_quota_mode normal" in txt
    assert "mp_autoteambalance 0" in txt
    assert "mp_limitteams 0" in txt
    assert f"mp_freezetime {s.freezetime}" in txt
    # Partida continua: tiempos fijos 60 y sin límite
    assert "mp_roundtime 60" in txt
    assert "mp_roundtime_defuse 60" in txt
    assert "mp_roundtime_hostage 60" in txt
    assert "mp_timelimit 0" in txt
    assert "mp_maxrounds 0" in txt
    assert "mp_ignore_round_win_conditions 1" in txt
    assert "mp_warmuptime 0" in txt
    assert "mp_do_warmup_period" not in txt
    assert "mp_restartgame" not in txt
    assert "mp_respawn_immunitytime 0" in txt  # solo dm
    assert 'echo "cs2bot: configuracion aplicada"' in txt
    assert "connect" not in txt.lower()
    assert "matchmaking" not in txt.lower()
    assert "sv_lan 0" not in txt


def test_match_cfg_comp_has_defuse_no_respawn() -> None:
    s = build_settings("comp")
    txt = render_match_cfg(s)
    assert "mp_roundtime 60" in txt
    assert "mp_roundtime_defuse 60" in txt
    assert "mp_roundtime_hostage 60" in txt
    assert "mp_timelimit 0" in txt
    assert "mp_maxrounds 0" in txt
    assert "mp_ignore_round_win_conditions 1" in txt
    assert "mp_respawn_immunitytime" not in txt


def test_match_cfg_duel_has_defuse() -> None:
    s = build_settings("duel")
    txt = render_match_cfg(s)
    assert "mp_roundtime_defuse 60" in txt
    assert "mp_roundtime_hostage 60" in txt
    assert "mp_timelimit 0" in txt
    assert "mp_maxrounds 0" in txt


def test_match_cfg_warmup() -> None:
    s = build_settings("dm", warmup=True)
    txt = render_match_cfg(s)
    assert "mp_warmuptime 30" in txt
    assert "mp_do_warmup_period" not in txt
    s2 = build_settings("dm", warmup=False)
    txt2 = render_match_cfg(s2)
    assert "mp_warmuptime 0" in txt2
    assert "mp_do_warmup_period" not in txt2


def test_match_cfg_cheats() -> None:
    s = build_settings("dm", cheats=True)
    txt = render_match_cfg(s)
    assert "mp_buy_anywhere 1" in txt
    assert "mp_startmoney 16000" in txt
    # Comentario documentado
    assert "solo para pruebas" in txt.lower()
    s2 = build_settings("dm", cheats=False)
    txt2 = render_match_cfg(s2)
    assert "mp_buy_anywhere" not in txt2
    assert "mp_startmoney" not in txt2


def test_match_cfg_no_forbidden() -> None:
    for preset in ("dm", "comp", "duel"):
        for cheats in (True, False):
            txt = render_match_cfg(build_settings(preset, cheats=cheats))
            low = txt.lower()
            assert "connect" not in low
            assert "matchmaking" not in low
            assert "sv_lan 0" not in txt
            txt2 = render_pre_cfg(build_settings(preset, cheats=cheats))
            low2 = txt2.lower()
            assert "connect" not in low2
            assert "matchmaking" not in low2
            assert "sv_lan 0" not in txt2


def test_write_match_cfgs_creates_files(tmp_path: Path) -> None:
    s = build_settings("dm")
    pre, match = write_match_cfgs(s, output_dir=tmp_path / "out")
    assert pre.name == "cs2bot_pre.cfg"
    assert match.name == "cs2bot_match.cfg"
    assert pre.exists()
    assert match.exists()
    assert pre.read_text(encoding="utf-8").strip() != ""
    assert match.read_text(encoding="utf-8").strip() != ""
    # Contenido debe ser igual a render
    assert pre.read_text(encoding="utf-8") == render_pre_cfg(s)
    assert match.read_text(encoding="utf-8") == render_match_cfg(s)


def test_write_default_uses_runs_match() -> None:
    # Por defecto debe ser <experiment.output_dir>/match
    s = build_settings("dm")
    pre, match = write_match_cfgs(s, output_dir=None)
    # No verificar ruta exacta, solo que contiene runs/match y existe
    assert "match" in str(pre)
    assert pre.exists()
    assert match.exists()
    # Limpiar para no ensuciar? No necesario, runs/match está en gitignore


def test_write_rejects_steamapps(tmp_path: Path) -> None:
    s = build_settings("dm")
    bad = tmp_path / "SteamApps" / "csgo"
    with pytest.raises(ValueError, match="steamapps"):
        write_match_cfgs(s, output_dir=bad)
    assert not bad.exists()
    # También case-insensitive con mayúsculas
    bad2 = tmp_path / "STEAMAPPS"
    with pytest.raises(ValueError, match="(?i)steamapps"):
        write_match_cfgs(s, output_dir=bad2)
    assert not bad2.exists()


def test_write_rejects_steamapps_no_create(tmp_path: Path) -> None:
    s = build_settings("dm")
    bad = tmp_path / "a" / "steamapps" / "b"
    with pytest.raises(ValueError):
        write_match_cfgs(s, output_dir=bad)
    # No debe haber creado nada dentro
    assert not (tmp_path / "a").exists()


def test_launch_options_contains_insecure() -> None:
    cfg = load_config()
    opts = render_launch_options(cfg)
    assert "-insecure" in opts
    assert "-novid" in opts
    assert "-console" in opts
    assert "-windowed" in opts
    assert "-noborder" in opts
    # No debe sugerir -w/-h: el juego debe ocupar todo el monitor porque la captura toma el monitor completo
    assert " -w " not in f" {opts} "
    assert " -h " not in f" {opts} "
    assert opts == "-insecure -novid -console -condebug -windowed -noborder"

    opts2 = render_launch_options(cfg, windowed=False)
    assert "-windowed" not in opts2
    assert "-noborder" not in opts2
    assert "-insecure" in opts2
    assert "-console" in opts2
    assert "-condebug" in opts2
    assert opts2 == "-insecure -novid -console -condebug"


def test_cli_difficulty_9_fails() -> None:
    result = runner.invoke(app, ["match-cfg", "--difficulty", "9"])
    assert result.exit_code != 0
    # Sin traceback
    assert "Traceback" not in result.stdout
    assert "Traceback" not in result.output
    # Mensaje claro (typer o pydantic)
    assert "difficulty" in result.output.lower() or "dificultad" in result.output.lower() or "3" in result.output


def test_cli_invalid_preset() -> None:
    result = runner.invoke(app, ["match-cfg", "--preset", "invalid"])
    assert result.exit_code != 0
    assert "Traceback" not in result.output


def test_cli_match_cfg_creates_files(tmp_path: Path) -> None:
    result = runner.invoke(app, ["match-cfg", "--preset", "dm", "--out-dir", str(tmp_path / "cli_out")])
    assert result.exit_code == 0, result.output
    assert "exec cs2bot_pre" in result.output
    assert "exec cs2bot_match" in result.output
    assert "map de_dust2" in result.output
    assert (tmp_path / "cli_out" / "cs2bot_pre.cfg").exists()
    assert (tmp_path / "cli_out" / "cs2bot_match.cfg").exists()
    out = result.output.lower()
    assert "connect" not in out
    assert "steamapps" in out.lower()  # menciona dónde copiar
    assert "-insecure" in result.output


def test_cli_steamapps_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "steamapps" / "test"
    result = runner.invoke(app, ["match-cfg", "--out-dir", str(bad)])
    assert result.exit_code != 0
    assert "steamapps" in result.output.lower()


def test_cli_launch_options() -> None:
    result = runner.invoke(app, ["launch-options"])
    assert result.exit_code == 0
    assert "-insecure" in result.output
    assert "-console" in result.output


def test_cli_overrides_and_none_ignored(tmp_path: Path) -> None:
    # Probar que --bots y --map se aplican
    out = tmp_path / "m_cli"
    result = runner.invoke(app, ["match-cfg", "--preset", "dm", "--map", "de_mirage", "--bots", "5", "--out-dir", str(out)])
    assert result.exit_code == 0
    content = (out / "cs2bot_match.cfg").read_text(encoding="utf-8")
    assert "bot_quota 5" in content
    assert "de_mirage" in result.output


def test_cfg_ascii_pure() -> None:
    # Los .cfg generados deben ser ASCII puro (sin tildes ni ñ) para evitar cp1252 en Windows
    from cs2bot.gsi.cfg import render_gsi_cfg
    from cs2bot.config import load_config

    cfg = load_config()
    for preset in ("dm", "comp", "duel"):
        for cheats in (True, False):
            s = build_settings(preset, cheats=cheats)
            assert render_pre_cfg(s).isascii(), f"pre cfg no ascii preset={preset} cheats={cheats}"
            assert render_match_cfg(s).isascii(), f"match cfg no ascii preset={preset} cheats={cheats}"
    # GSI cfg
    assert render_gsi_cfg(cfg).isascii()
    # Archivos escritos también deben ser ascii
    import tempfile
    from pathlib import Path
    import os

    s = build_settings("dm")
    pre, match = write_match_cfgs(s, output_dir=Path(tempfile.mkdtemp()))
    assert pre.read_bytes().decode("utf-8").isascii()
    assert match.read_bytes().decode("utf-8").isascii()
    # verificar que usan \n puro, no CRLF
    assert b"\r\n" not in pre.read_bytes()
    assert b"\r\n" not in match.read_bytes()
