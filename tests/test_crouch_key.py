"""Tests de teclas configurables para agacharse (4-KEYS)."""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest
from typer.testing import CliRunner

from cs2bot.config import AppConfig, load_config
from cs2bot.control.keys import SCANCODES, resolve_scancode
from cs2bot.main import app

runner = CliRunner()


def test_keys_map_has_required_keys():
    """shift, ctrl, alt, space, w a s d, r, e, 1..5, tab existen."""
    required = ["shift", "ctrl", "alt", "space", "w", "a", "s", "d", "r", "e", "1", "2", "3", "4", "5", "tab"]
    for name in required:
        assert name in SCANCODES, f"falta {name} en SCANCODES"
        sc = SCANCODES[name]
        assert isinstance(sc, int)
        assert 0x01 <= sc <= 0xFF, f"scancode fuera de rango para {name}: {sc:#x}"
        # verificar que resolve funciona
        assert resolve_scancode(name) == sc
        # case insensitive
        assert resolve_scancode(name.upper()) == sc


def test_keys_all_valid_scancode_and_no_duplicates():
    """Todas las teclas del mapa tienen scancode válido y no hay duplicados."""
    values = list(SCANCODES.values())
    assert len(values) == len(set(values)), f"duplicados en SCANCODES: {values}"
    for name, code in SCANCODES.items():
        assert isinstance(code, int), f"{name} no es int"
        assert 0x01 <= code <= 0xFF, f"{name} scancode inválido {code:#x}"


def test_config_keys_defaults():
    """Defaults de config keys son los de CS2: forward w, etc. crouch ctrl, walk shift."""
    cfg = load_config()
    # Verificar defaults si no hay config.yaml custom, pero repo ahora tiene shift/ctrl invertido
    # Por eso testeamos que tanto forward como defaults existan y sean válidos,
    # y que el modelo por defecto (sin archivo) tenga crouch ctrl
    default = AppConfig.model_validate(
        {
            "game": {"process_name": "cs2.exe", "window_title": "CS2"},
            "gsi": {"auth_token": "tok"},
            "capture": {"width": 1280, "height": 720},
            "input": {"emergency_key": "f10"},
            "experiment": {"output_dir": "runs"},
        }
    )
    assert default.keys.forward == "w"
    assert default.keys.back == "s"
    assert default.keys.left == "a"
    assert default.keys.right == "d"
    assert default.keys.jump == "space"
    assert default.keys.crouch == "ctrl"
    assert default.keys.walk == "shift"
    assert default.keys.reload == "r"
    assert default.keys.use == "e"


def test_config_keys_repo_has_shift():
    """config/config.yaml del repo tiene crouch shift y walk ctrl (config usuario)."""
    cfg = load_config()
    assert cfg.keys.crouch == "shift", "repo debe tener crouch shift para el usuario"
    assert cfg.keys.walk == "ctrl"


def test_config_keys_invalid_fails(tmp_path: Path):
    """Nombre inválido en config falla con ConfigError."""
    bad_yaml = textwrap.dedent(
        """
        game:
          process_name: "cs2.exe"
          window_title: "Counter-Strike 2"
        gsi:
          host: "127.0.0.1"
          port: 3000
          auth_token: "tok"
        capture:
          monitor: 1
          width: 1280
          height: 720
          target_fps: 30
        input:
          emergency_key: "f10"
        keys:
          forward: "w"
          crouch: "teclanoexiste"
        experiment:
          output_dir: "runs"
        """
    )
    p = tmp_path / "bad.yaml"
    p.write_text(bad_yaml, encoding="utf-8")
    from cs2bot.config import ConfigError

    with pytest.raises(ConfigError) as exc:
        load_config(p)
    assert "teclanoexiste" in str(exc.value).lower() or "desconocida" in str(exc.value).lower()


def test_input_test_crouch_from_config():
    """La tecla de crouch sale de la config (shift en repo)."""
    result = runner.invoke(app, ["input-test", "--dry-run", "--countdown", "0", "--only", "crouch"])
    assert result.exit_code == 0, result.output
    assert "agacharse" in result.output.lower()
    # config del repo tiene shift
    assert "agacharse 0.3s (shift)" in result.output
    # eventos deben ser de shift scancode 0x2A=42
    assert "42" in result.output  # shift scancode


def test_input_test_crouch_override():
    """--crouch-key la sobrescribe."""
    result = runner.invoke(
        app, ["input-test", "--dry-run", "--countdown", "0", "--only", "crouch", "--crouch-key", "ctrl"]
    )
    assert result.exit_code == 0, result.output
    assert "agacharse 0.3s (ctrl)" in result.output
    assert "29" in result.output  # ctrl scancode 0x1D=29
    assert "42" not in result.output


def test_input_test_crouch_with_all():
    """Con --only all debe usar esa tecla."""
    result = runner.invoke(
        app, ["input-test", "--dry-run", "--countdown", "0", "--only", "all", "--crouch-key", "alt"]
    )
    assert result.exit_code == 0, result.output
    assert "agacharse" in result.output.lower()
    assert "agacharse 0.3s (alt)" in result.output
    # alt scancode 0x38=56
    assert "56" in result.output


def test_input_test_crouch_invalid_fails_exit2():
    """Nombre inválido falla con exit 2."""
    result = runner.invoke(
        app, ["input-test", "--dry-run", "--countdown", "0", "--only", "crouch", "--crouch-key", "invalidkey999"]
    )
    assert result.exit_code == 2
    assert "crouch-key" in result.output.lower() or "tecla invalida" in result.output.lower()


def test_input_test_crouch_text_names_key():
    """Los textos de salida deben nombrar la tecla usada."""
    result = runner.invoke(
        app, ["input-test", "--dry-run", "--countdown", "0", "--only", "crouch", "--hold", "2.0", "--crouch-key", "shift"]
    )
    assert result.exit_code == 0, result.output
    assert "agacharse 2s (shift)" in result.output or "agacharse 2.0s (shift)" in result.output
    # default hold 0.3 con shift
    result2 = runner.invoke(app, ["input-test", "--dry-run", "--countdown", "0", "--only", "crouch"])
    assert "agacharse 0.3s (shift)" in result2.output


def test_input_test_crouch_with_custom_config(tmp_path: Path):
    """Si config tiene crouch ctrl, input-test lo usa sin --crouch-key."""
    # Crear config custom con crouch ctrl
    custom = textwrap.dedent(
        """
        game:
          process_name: "cs2.exe"
          window_title: "Counter-Strike 2"
        gsi:
          host: "127.0.0.1"
          port: 3000
          auth_token: "tok"
        capture:
          monitor: 1
          width: 1280
          height: 720
          target_fps: 30
        input:
          emergency_key: "f10"
        keys:
          crouch: "ctrl"
        experiment:
          output_dir: "runs"
        """
    )
    p = tmp_path / "cfg.yaml"
    p.write_text(custom, encoding="utf-8")
    result = runner.invoke(app, ["input-test", "--dry-run", "--countdown", "0", "--only", "crouch", "--config", str(p)])
    assert result.exit_code == 0, result.output
    assert "agacharse 0.3s (ctrl)" in result.output
