"""Tests de los modelos tolerantes de GSI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from cs2bot.gsi.models import GameState, parse_gamestate

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def load_sample() -> dict[str, Any]:
    """Payload realista de GSI guardado en tests/fixtures."""
    return json.loads((FIXTURES_DIR / "gsi_sample.json").read_text(encoding="utf-8"))


def test_parse_full_payload() -> None:
    """Un payload completo se mapea a todos los modelos."""
    state = parse_gamestate(load_sample())

    assert isinstance(state, GameState)
    assert state.received_at > 0
    assert state.provider is not None
    assert state.provider["appid"] == 730
    assert state.map is not None
    assert state.map.name == "de_dust2"
    assert state.map.round == 3
    assert state.map.team_ct is not None and state.map.team_ct.score == 2
    assert state.map.team_t is not None and state.map.team_t.score == 1
    assert state.round is not None
    assert state.round.phase == "live"
    assert state.round.win_team == "CT"

    player = state.player
    assert player is not None
    assert player.steamid == "76561198000000001"
    assert player.team == "CT"
    assert player.state is not None
    assert player.state.health == 100
    assert player.state.armor == 50
    assert player.state.money == 2250
    assert player.state.round_kills == 2
    assert player.match_stats["kills"] == 2
    assert player.match_stats["deaths"] == 0
    assert set(player.weapons) == {"weapon_0", "weapon_1", "weapon_2"}
    assert player.weapons["weapon_2"].name == "weapon_ak47"

    assert state.auth == {"token": "cs2bot-local-token"}


def test_parse_empty_payload() -> None:
    """Un payload vacío no explota: todo queda en None o vacío."""
    state = parse_gamestate({})

    assert state.provider is None
    assert state.map is None
    assert state.round is None
    assert state.player is None
    assert state.auth is None
    assert state.active_weapon is None
    assert state.received_at > 0


def test_parse_ignores_extra_fields() -> None:
    """Los campos desconocidos se ignoran sin error."""
    payload = load_sample()
    payload["seccion_inventada"] = {"a": 1}
    payload["map"]["campo_futuro"] = [1, 2, 3]
    payload["player"]["state"]["nuevo_stat"] = 99

    state = parse_gamestate(payload)

    assert state.map is not None and state.map.name == "de_dust2"
    assert not hasattr(state, "seccion_inventada")
    assert state.model_dump().get("seccion_inventada") is None


def test_active_weapon() -> None:
    """``active_weapon`` devuelve el arma con state == 'active'."""
    state = parse_gamestate(load_sample())

    weapon = state.active_weapon
    assert weapon is not None
    assert weapon.name == "weapon_ak47"
    assert weapon.ammo_clip == 30
    assert weapon.ammo_reserve == 90


def test_active_weapon_without_active_state() -> None:
    """Sin arma activa, ``active_weapon`` es ``None``."""
    payload = load_sample()
    for weapon in payload["player"]["weapons"].values():
        weapon["state"] = "holstered"

    state = parse_gamestate(payload)

    assert state.active_weapon is None


def test_received_at_is_set_on_parse() -> None:
    """``received_at`` refleja el momento de recepción, no el del payload."""
    payload = load_sample()
    payload.pop("auth")

    state = parse_gamestate(payload)

    assert isinstance(state.received_at, float)
    assert state.received_at > 0


@pytest.mark.parametrize(
    "payload",
    [
        {"map": "esto-no-es-un-objeto"},
        {"player": {"state": {"health": "mucho"}}},
    ],
    ids=["map_str", "health_str"],
)
def test_parse_wrong_types_does_not_raise(payload: dict[str, Any]) -> None:
    """Tipos incompatibles no lanzan: se devuelve un estado vacío."""
    state = parse_gamestate(payload)

    assert state.map is None or state.map.name is None
    assert state.received_at > 0
