"""Tests del grabador de estados GSI en JSONL."""

from __future__ import annotations

import json
from pathlib import Path

from cs2bot.gsi.models import parse_gamestate
from cs2bot.gsi.recorder import StateRecorder


def sample_state():
    """Estado parseado desde el fixture realista."""
    payload = json.loads(
        (Path(__file__).parent / "fixtures" / "gsi_sample.json").read_text(encoding="utf-8")
    )
    return parse_gamestate(payload)


def test_recorder_creates_jsonl(tmp_path: Path) -> None:
    """Se crea runs/<fecha>/gsi.jsonl al instanciar el grabador."""
    with StateRecorder(tmp_path) as recorder:
        path = recorder.path
        assert path.name == "gsi.jsonl"
        assert path.parent.parent == tmp_path
        assert path.is_file()


def test_recorder_writes_one_line_per_state(tmp_path: Path) -> None:
    """Cada estado se guarda como una línea JSON con ``received_at``."""
    state = sample_state()

    with StateRecorder(tmp_path) as recorder:
        recorder.record(state)
        recorder.record(state)
        path = recorder.path

    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2

    first = json.loads(lines[0])
    assert first["map"]["name"] == "de_dust2"
    assert first["player"]["state"]["health"] == 100
    assert first["received_at"] == state.received_at


def test_recorder_does_not_store_auth_token(tmp_path: Path) -> None:
    """El token de auth nunca se escribe en el JSONL."""
    with StateRecorder(tmp_path) as recorder:
        recorder.record(sample_state())
        path = recorder.path

    content = path.read_text(encoding="utf-8")
    assert "auth" not in json.loads(content.splitlines()[0])
    assert "cs2bot-local-token" not in content


def test_recorder_close_is_idempotent(tmp_path: Path) -> None:
    """``close()`` se puede llamar dos veces sin error."""
    recorder = StateRecorder(tmp_path)
    recorder.record(sample_state())
    recorder.close()
    recorder.close()
