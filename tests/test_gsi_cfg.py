"""Tests de generación del archivo .cfg de GSI."""

from __future__ import annotations

from pathlib import Path

import pytest

from cs2bot.config import AppConfig, load_config
from cs2bot.gsi.cfg import GSI_CFG_FILENAME, render_gsi_cfg, write_gsi_cfg


@pytest.fixture()
def config() -> AppConfig:
    """Configuración real del repositorio."""
    return load_config()


def test_render_contains_uri_token_and_sections(config: AppConfig) -> None:
    """El .cfg incluye URI, token, tiempos y todas las secciones pedidas."""
    rendered = render_gsi_cfg(config)

    assert f'"uri" "http://{config.gsi.host}:{config.gsi.port}"' in rendered
    assert f'"token" "{config.gsi.auth_token}"' in rendered
    assert '"timeout" "5.0"' in rendered
    assert '"buffer" "0.1"' in rendered
    assert '"throttle" "0.1"' in rendered
    assert '"heartbeat" "10.0"' in rendered

    for section in (
        "provider",
        "map",
        "round",
        "player_id",
        "player_state",
        "player_weapons",
        "player_match_stats",
    ):
        assert f'"{section}" "1"' in rendered


def test_write_gsi_cfg_creates_file(config: AppConfig, tmp_path: Path) -> None:
    """Escribe el archivo en la carpeta indicada y devuelve su ruta."""
    target = tmp_path / "salida"

    path = write_gsi_cfg(config, target)

    assert path == target / GSI_CFG_FILENAME
    assert path.is_file()
    assert path.read_text(encoding="utf-8") == render_gsi_cfg(config)


def test_write_gsi_cfg_defaults_to_experiment_dir(
    config: AppConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sin ``output_dir`` usa ``experiment.output_dir`` relativo al proyecto."""
    import cs2bot.gsi.cfg as cfg_module

    monkeypatch.setattr(cfg_module, "PROJECT_ROOT", tmp_path)

    path = write_gsi_cfg(config)

    assert path == tmp_path / config.experiment.output_dir / GSI_CFG_FILENAME
    assert path.is_file()


@pytest.mark.parametrize(
    "bad_dir",
    [
        "steamapps/common/Counter-Strike Global Offensive/game/csgo/cfg",
        "SteamApps",
        "algo/STEAMAPPS/otro",
    ],
)
def test_write_gsi_cfg_refuses_steamapps(
    config: AppConfig, tmp_path: Path, bad_dir: str
) -> None:
    """Se niega a escribir si la ruta contiene 'steamapps'."""
    with pytest.raises(ValueError, match="steamapps"):
        write_gsi_cfg(config, tmp_path / bad_dir)
