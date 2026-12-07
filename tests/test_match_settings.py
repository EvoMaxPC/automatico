"""Tests de presets y validación de MatchSettings."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from cs2bot.match.settings import PRESETS, MatchSettings, build_settings


def test_presets_exist_and_bots() -> None:
    """Los tres presets existen con bots correctos."""
    assert PRESETS["dm"]["bots"] == 8
    assert PRESETS["comp"]["bots"] == 9
    assert PRESETS["duel"]["bots"] == 1
    assert build_settings("dm").bots == 8
    assert build_settings("comp").bots == 9
    assert build_settings("duel").bots == 1


def test_presets_freezetime_and_roundtime() -> None:
    """Cada preset tiene freezetime y roundtime definidos."""
    dm = build_settings("dm")
    comp = build_settings("comp")
    duel = build_settings("duel")
    # dm freezetime pequeño, comp mayor
    assert dm.freezetime == PRESETS["dm"]["freezetime"]
    assert comp.freezetime == PRESETS["comp"]["freezetime"]
    assert duel.freezetime == PRESETS["duel"]["freezetime"]
    assert dm.roundtime_minutes == PRESETS["dm"]["roundtime_minutes"]
    assert comp.roundtime_minutes == PRESETS["comp"]["roundtime_minutes"]


def test_override_respected() -> None:
    """Overrides explícitos reemplazan el preset."""
    s = build_settings("dm", bots=5, difficulty=2, map_name="de_mirage")
    assert s.bots == 5
    assert s.difficulty == 2
    assert s.map_name == "de_mirage"
    assert s.preset == "dm"


def test_none_ignored() -> None:
    """None se ignora y se usa default del preset."""
    s = build_settings("dm", bots=None, map_name=None, freezetime=None)
    assert s.bots == 8
    assert s.map_name == "de_dust2"
    assert s.freezetime == PRESETS["dm"]["freezetime"]

    s2 = build_settings("comp", bots=None, roundtime_minutes=None)
    assert s2.bots == 9
    assert s2.roundtime_minutes == PRESETS["comp"]["roundtime_minutes"]


def test_map_name_regex() -> None:
    assert build_settings("dm", map_name="de_dust2").map_name == "de_dust2"
    assert build_settings("dm", map_name="de_inferno").map_name == "de_inferno"
    with pytest.raises(ValidationError):
        build_settings("dm", map_name="Invalid-Map")
    with pytest.raises(ValidationError):
        build_settings("dm", map_name="de dust2")
    with pytest.raises(ValidationError):
        build_settings("dm", map_name="DE_DUST2")


def test_bots_range() -> None:
    with pytest.raises(ValidationError):
        build_settings("dm", bots=0)
    with pytest.raises(ValidationError):
        build_settings("dm", bots=21)
    assert build_settings("dm", bots=1).bots == 1
    assert build_settings("dm", bots=20).bots == 20


def test_difficulty_range() -> None:
    with pytest.raises(ValidationError):
        build_settings("dm", difficulty=4)
    with pytest.raises(ValidationError):
        build_settings("dm", difficulty=-1)
    assert build_settings("dm", difficulty=0).difficulty == 0
    assert build_settings("dm", difficulty=3).difficulty == 3


def test_freezetime_ge_0() -> None:
    with pytest.raises(ValidationError):
        build_settings("dm", freezetime=-1)
    assert build_settings("dm", freezetime=0).freezetime == 0


def test_roundtime_range() -> None:
    with pytest.raises(ValidationError):
        build_settings("dm", roundtime_minutes=0)
    with pytest.raises(ValidationError):
        build_settings("dm", roundtime_minutes=61)
    assert build_settings("dm", roundtime_minutes=1).roundtime_minutes == 1
    assert build_settings("dm", roundtime_minutes=60).roundtime_minutes == 60


def test_cheats_and_warmup_defaults() -> None:
    s = build_settings("dm")
    assert s.cheats is False
    assert s.warmup is False
    assert build_settings("dm", cheats=True).cheats is True
    assert build_settings("dm", warmup=True).warmup is True


def test_extra_forbid() -> None:
    with pytest.raises(ValidationError):
        MatchSettings(preset="dm", bots=5, unknown_field=1)  # type: ignore[call-arg]


def test_invalid_preset() -> None:
    with pytest.raises(ValidationError):
        build_settings("invalid")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        MatchSettings(preset="dm2", bots=5)  # type: ignore[arg-type]
