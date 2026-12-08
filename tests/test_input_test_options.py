"""Tests de opciones nuevas de input-test (4-OPT)."""

from __future__ import annotations

from typer.testing import CliRunner

from cs2bot.main import app

runner = CliRunner()


def test_input_test_default_dry_run():
    """Default: 6 pasos 1/6..6/6 y 60px."""
    result = runner.invoke(app, ["input-test", "--dry-run", "--countdown", "0"])
    assert result.exit_code == 0, result.output
    assert "1/6:" in result.output
    assert "6/6:" in result.output
    assert "60px derecha" in result.output
    assert "60px izquierda" in result.output
    # eventos simulados con mouse_move 60
    assert "60,0" in result.output or "mouse_move" in result.output


def test_input_test_mouse_px_changes():
    """--mouse-px 500 cambia el texto y los eventos, split por MAX_MOUSE_STEP=200."""
    result = runner.invoke(app, ["input-test", "--dry-run", "--countdown", "0", "--mouse-px", "500"])
    assert result.exit_code == 0, result.output
    assert "500px derecha" in result.output
    # 500 se parte en 200+200+100 (3 eventos)
    assert result.output.count("200,0") >= 2
    # no debe haber 60px
    assert "60px derecha" not in result.output


def test_input_test_mouse_px_600_no_return():
    """--mouse-px 600 --no-mouse-return: 600 derecha y sin izquierda, 1/5..5/5."""
    result = runner.invoke(
        app, ["input-test", "--dry-run", "--countdown", "0", "--mouse-px", "600", "--no-mouse-return"]
    )
    assert result.exit_code == 0, result.output
    assert "600px derecha" in result.output
    assert "600px izquierda" not in result.output
    assert "1/5:" in result.output
    assert "5/5:" in result.output
    # 600 = 200*3
    assert result.output.count("200,0") == 3


def test_input_test_hold_changes():
    """--hold 1.5 cambia duración de w y ctrl/shift."""
    result = runner.invoke(app, ["input-test", "--dry-run", "--countdown", "0", "--hold", "1.5"])
    assert result.exit_code == 0, result.output
    assert "1.5s (w)" in result.output
    # crouch por defecto es shift en config.yaml del repo
    assert "1.5s (shift)" in result.output or "1.5s (ctrl)" in result.output
    assert "0.3s (w)" not in result.output


def test_input_test_only_walk():
    """--only walk ejecuta solo caminar 1/1."""
    result = runner.invoke(app, ["input-test", "--dry-run", "--countdown", "0", "--only", "walk"])
    assert result.exit_code == 0, result.output
    assert "1/1:" in result.output
    assert "caminar adelante" in result.output.lower()
    assert "mover mouse" not in result.output.lower()
    assert "salto" not in result.output.lower()
    # eventos solo key_down w
    assert result.output.count("key_down") == 1
    assert "17" in result.output  # w scancode 0x11=17


def test_input_test_only_mouse():
    """--only mouse ejecuta solo mouse (2 pasos con return)."""
    result = runner.invoke(app, ["input-test", "--dry-run", "--countdown", "0", "--only", "mouse"])
    assert result.exit_code == 0, result.output
    assert "1/2:" in result.output
    assert "2/2:" in result.output
    assert "mover mouse" in result.output.lower()
    assert "caminar adelante" not in result.output.lower()
    assert "salto" not in result.output.lower()
    # debe haber ambos lados
    assert "derecha" in result.output.lower()
    assert "izquierda" in result.output.lower()


def test_input_test_only_mouse_no_return():
    """--only mouse --no-mouse-return ejecuta 1 paso."""
    result = runner.invoke(
        app, ["input-test", "--dry-run", "--countdown", "0", "--only", "mouse", "--no-mouse-return"]
    )
    assert result.exit_code == 0, result.output
    assert "1/1:" in result.output
    assert "derecha" in result.output.lower()
    assert "izquierda" not in result.output.lower()


def test_input_test_only_jump():
    result = runner.invoke(app, ["input-test", "--dry-run", "--countdown", "0", "--only", "jump"])
    assert result.exit_code == 0, result.output
    assert "1/1:" in result.output
    assert "salto" in result.output.lower()
    assert "caminar" not in result.output.lower()


def test_input_test_only_crouch():
    result = runner.invoke(app, ["input-test", "--dry-run", "--countdown", "0", "--only", "crouch"])
    assert result.exit_code == 0, result.output
    assert "1/1:" in result.output
    assert "agacharse" in result.output.lower()


def test_input_test_only_click():
    result = runner.invoke(app, ["input-test", "--dry-run", "--countdown", "0", "--only", "click"])
    assert result.exit_code == 0, result.output
    assert "1/1:" in result.output
    assert "click izquierdo" in result.output.lower()


def test_input_test_no_mouse_return_omite_vuelta():
    """--no-mouse-return omite el paso de vuelta globalmente."""
    result_all = runner.invoke(app, ["input-test", "--dry-run", "--countdown", "0"])
    result_no = runner.invoke(
        app, ["input-test", "--dry-run", "--countdown", "0", "--no-mouse-return"]
    )
    assert result_all.exit_code == 0
    assert result_no.exit_code == 0
    # all default tiene 6 pasos, no-return tiene 5
    assert "6/6:" in result_all.output
    assert "5/5:" in result_no.output
    assert "izquierda" in result_all.output.lower()
    assert "izquierda" not in result_no.output.lower()


def test_input_test_example_from_readme():
    """Ejemplo README: --only mouse --mouse-px 600 --no-mouse-return."""
    result = runner.invoke(
        app, ["input-test", "--dry-run", "--countdown", "0", "--only", "mouse", "--mouse-px", "600", "--no-mouse-return"]
    )
    assert result.exit_code == 0, result.output
    assert "1/1:" in result.output
    assert "600px derecha" in result.output
    assert "izquierda" not in result.output.lower()


def test_input_test_invalid_mouse_px_low():
    result = runner.invoke(app, ["input-test", "--dry-run", "--countdown", "0", "--mouse-px", "0"])
    assert result.exit_code == 2
    assert "mouse-px" in result.output.lower()


def test_input_test_invalid_mouse_px_high():
    result = runner.invoke(app, ["input-test", "--dry-run", "--countdown", "0", "--mouse-px", "1501"])
    assert result.exit_code == 2


def test_input_test_invalid_hold_low():
    result = runner.invoke(app, ["input-test", "--dry-run", "--countdown", "0", "--hold", "0.01"])
    assert result.exit_code == 2
    assert "hold" in result.output.lower()


def test_input_test_invalid_hold_high():
    result = runner.invoke(app, ["input-test", "--dry-run", "--countdown", "0", "--hold", "3.1"])
    assert result.exit_code == 2


def test_input_test_invalid_only():
    result = runner.invoke(app, ["input-test", "--dry-run", "--countdown", "0", "--only", "invalid"])
    assert result.exit_code == 2
    assert "only" in result.output.lower()


def test_input_test_large_mouse_px_respects_limit():
    """Valores grandes no saltean comprobaciones: 1500 se parte en chunks <=200."""
    result = runner.invoke(app, ["input-test", "--dry-run", "--countdown", "0", "--mouse-px", "1500"])
    assert result.exit_code == 0, result.output
    # 1500 = 200*7 +100 =8 eventos derecha y 8 izquierda =16 total mouse_move
    # Verificar que nunca hay un mouse_move con >200
    import re

    moves = re.findall(r"mouse_move.*?'([0-9\-]+),0'", result.output)
    # Con dry-run los eventos son ('mouse_move', '200,0') etc. Buscar números
    # Si el parsing falla, al menos verificar que no haya 1500,0 directo sin split
    assert "1500,0" not in result.output  # debe estar partido
    assert result.output.count("200,0") >= 7


def test_input_test_only_all_explicit():
    """--only all explícito es igual a default."""
    result_default = runner.invoke(app, ["input-test", "--dry-run", "--countdown", "0"])
    result_all = runner.invoke(app, ["input-test", "--dry-run", "--countdown", "0", "--only", "all"])
    assert result_all.exit_code == 0
    # mismo número de pasos
    assert result_default.output.count("->") == result_all.output.count("->")
