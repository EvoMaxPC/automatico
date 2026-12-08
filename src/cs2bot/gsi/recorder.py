"""Grabador de estados GSI en formato JSONL."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from types import TracebackType
from typing import Self

from cs2bot.gsi.models import GameState


class StateRecorder:
    """Guarda cada ``GameState`` como una línea JSON en ``runs/<fecha>/gsi.jsonl``.

    El token de autenticación nunca se escribe en disco.
    """

    def __init__(self, output_dir: Path) -> None:
        """Crea la carpeta de la corrida y abre el archivo JSONL."""
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir = Path(output_dir) / stamp
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.run_dir / "gsi.jsonl"
        self._file = self.path.open("w", encoding="utf-8", newline="\n")

    def record(self, state: GameState) -> None:
        """Escribe un estado como una línea JSON (sin ``auth``) y hace flush."""
        data = state.model_dump()
        data.pop("auth", None)
        self._file.write(json.dumps(data, ensure_ascii=False) + "\n")
        self._file.flush()

    def close(self) -> None:
        """Cierra el archivo (idempotente)."""
        if not self._file.closed:
            self._file.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
