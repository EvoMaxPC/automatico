"""Tests del servidor GSI local (sin CS2 y sin red externa)."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from cs2bot.config import AppConfig, load_config
from cs2bot.gsi.models import GameState
from cs2bot.gsi.server import GSIServer

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def load_sample() -> dict[str, Any]:
    """Payload realista de GSI guardado en tests/fixtures."""
    return json.loads((FIXTURES_DIR / "gsi_sample.json").read_text(encoding="utf-8"))


@pytest.fixture()
def config() -> AppConfig:
    """Configuración del repo con puerto efímero para tests."""
    cfg = load_config()
    return cfg.model_copy(update={"gsi": cfg.gsi.model_copy(update={"port": 0})})


@pytest.fixture()
def server(config: AppConfig) -> Iterator[GSIServer]:
    """Servidor GSI levantado en un puerto libre."""
    with GSIServer(config) as running:
        yield running


def post(port: int, payload: Any) -> int:
    """Envía un POST al servidor y devuelve el código HTTP."""
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return int(response.status)
    except urllib.error.HTTPError as exc:
        return int(exc.code)


def test_post_with_valid_token(server: GSIServer) -> None:
    """POST con token correcto responde 200 y actualiza ``latest()``."""
    assert server.latest() is None

    status = post(server.port, load_sample())

    assert status == 200
    state = server.latest()
    assert state is not None
    assert state.map is not None and state.map.name == "de_dust2"
    assert state.player is not None and state.player.name == "cs2bot"


def test_post_with_wrong_token(server: GSIServer) -> None:
    """POST con token incorrecto responde 403 y no actualiza el estado."""
    payload = load_sample()
    payload["auth"]["token"] = "token-equivocado"

    status = post(server.port, payload)

    assert status == 403
    assert server.latest() is None


def test_post_without_auth(server: GSIServer) -> None:
    """POST sin sección auth responde 403."""
    payload = load_sample()
    payload.pop("auth")

    assert post(server.port, payload) == 403
    assert server.latest() is None


def test_post_with_invalid_json(server: GSIServer) -> None:
    """JSON inválido responde 400."""
    request = urllib.request.Request(
        f"http://127.0.0.1:{server.port}/",
        data=b"esto no es json",
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        urllib.request.urlopen(request, timeout=5)

    assert exc_info.value.code == 400
    assert server.latest() is None


def test_get_is_not_allowed(server: GSIServer) -> None:
    """GET responde 405."""
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        urllib.request.urlopen(f"http://127.0.0.1:{server.port}/", timeout=5)

    assert exc_info.value.code == 405


def test_callback_is_called(config: AppConfig) -> None:
    """``on_state`` recibe el estado parseado."""
    received: list[GameState] = []

    with GSIServer(config, on_state=received.append) as running:
        assert post(running.port, load_sample()) == 200

    assert len(received) == 1
    assert received[0].provider is not None
    assert received[0].provider["appid"] == 730


def test_callback_exception_does_not_kill_server(config: AppConfig) -> None:
    """Una excepción en el callback se loguea pero el servidor sigue vivo."""
    calls: list[int] = []

    def boom(state: GameState) -> None:
        calls.append(1)
        raise RuntimeError("fallo intencional en el callback")

    with GSIServer(config, on_state=boom) as running:
        assert post(running.port, load_sample()) == 200
        assert post(running.port, load_sample()) == 200
        port = running.port

    assert len(calls) == 2
    assert port > 0


def test_wait_for_state(config: AppConfig) -> None:
    """``wait_for_state`` despierta cuando llega un estado."""

    def send_later(port: int) -> None:
        post(port, load_sample())

    with GSIServer(config) as server:
        timer = threading.Timer(0.2, send_later, args=(server.port,))
        timer.start()
        try:
            state = server.wait_for_state(timeout=5.0)
        finally:
            timer.cancel()

    assert state is not None
    assert state.round is not None and state.round.phase == "live"


def test_wait_for_state_timeout(config: AppConfig) -> None:
    """Sin estados, ``wait_for_state`` devuelve ``None`` al vencer el timeout."""
    with GSIServer(config) as server:
        assert server.wait_for_state(timeout=0.2) is None


def test_port_zero_assigns_real_port(server: GSIServer) -> None:
    """Con ``port=0`` la propiedad ``port`` expone el puerto real."""
    assert server.port > 0
