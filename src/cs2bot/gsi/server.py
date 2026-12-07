"""Receptor HTTP local de Game State Integration (solo librería estándar)."""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import TracebackType
from typing import Any, Self

from cs2bot.config import AppConfig
from cs2bot.gsi.models import GameState, parse_gamestate

logger = logging.getLogger(__name__)

LOCALHOST_ADDRESSES = frozenset({"127.0.0.1", "::1", "::ffff:127.0.0.1"})


class GSIServer:
    """Servidor HTTP que recibe POSTs de GSI y expone el último estado."""

    def __init__(
        self,
        config: AppConfig,
        on_state: Callable[[GameState], None] | None = None,
    ) -> None:
        """Prepara el servidor; se pone a escuchar recién con ``start()``."""
        self._config = config
        self._on_state = on_state
        self._expected_token = config.gsi.auth_token
        self._lock = threading.Lock()
        self._latest: GameState | None = None
        self._state_available = threading.Condition(self._lock)
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._active_event = threading.Event()

    # -- API pública ---------------------------------------------------

    @property
    def port(self) -> int:
        """Puerto real en el que escucha (útil con ``port=0``)."""
        if self._httpd is None:
            return int(self._config.gsi.port)
        return int(self._httpd.server_address[1])

    def start(self) -> None:
        """Arranca el servidor en un thread daemon."""
        if self._httpd is not None:
            return
        httpd = ThreadingHTTPServer(
            (self._config.gsi.host, int(self._config.gsi.port)),
            self._make_handler(),
        )
        httpd.daemon_threads = True
        self._httpd = httpd
        self._active_event.set()
        thread = threading.Thread(
            target=httpd.serve_forever,
            name="cs2bot-gsi-server",
            daemon=True,
        )
        self._thread = thread
        thread.start()
        logger.info(
            "GSI escuchando en http://%s:%d", self._config.gsi.host, self.port
        )

    def stop(self) -> None:
        """Detiene el servidor y espera al thread."""
        httpd, thread = self._httpd, self._thread
        self._httpd = None
        self._thread = None
        self._active_event.clear()
        if httpd is not None:
            httpd.shutdown()
            httpd.server_close()
        if thread is not None:
            thread.join(timeout=5.0)
        logger.info("GSI detenido")

    def latest(self) -> GameState | None:
        """Devuelve el último estado recibido, o ``None``."""
        with self._lock:
            return self._latest

    def wait_for_state(self, timeout: float) -> GameState | None:
        """Espera hasta ``timeout`` segundos a que llegue un estado."""
        with self._state_available:
            self._state_available.wait_for(
                lambda: self._latest is not None or not self._active_event.is_set(),
                timeout=timeout,
            )
            return self._latest

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.stop()

    # -- Internos ------------------------------------------------------

    def _publish(self, state: GameState) -> None:
        """Guarda el estado (thread-safe) y notifica a quien espere."""
        with self._state_available:
            self._latest = state
            self._state_available.notify_all()

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        """Crea la clase de handler ligada a esta instancia."""
        server = self

        class _Handler(BaseHTTPRequestHandler):
            server_version = "cs2bot-gsi/0.1"
            sys_version = ""

            def log_message(self, fmt: str, *args: Any) -> None:
                """Silencia el log por request y delega a logging del proyecto."""
                logger.debug("GSI %s - %s", self.address_string(), fmt % args)

            def _reply(self, status: HTTPStatus) -> None:
                self.send_response(status)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_GET(self) -> None:  # noqa: N802 (nombre impuesto por la stdlib)
                self._reply(HTTPStatus.METHOD_NOT_ALLOWED)

            def do_POST(self) -> None:  # noqa: N802 (nombre impuesto por la stdlib)
                if not self._is_local_client():
                    logger.warning(
                        "GSI: conexión rechazada desde %s (solo 127.0.0.1)",
                        self.client_address[0],
                    )
                    self._reply(HTTPStatus.FORBIDDEN)
                    return

                payload = self._read_json()
                if payload is None:
                    self._reply(HTTPStatus.BAD_REQUEST)
                    return

                if not server._token_is_valid(payload):
                    logger.warning("GSI: token de autenticación inválido")
                    self._reply(HTTPStatus.FORBIDDEN)
                    return

                state = parse_gamestate(payload)
                server._publish(state)
                self._reply(HTTPStatus.OK)
                server._dispatch(state)

            def _is_local_client(self) -> bool:
                return self.client_address[0] in LOCALHOST_ADDRESSES

            def _read_json(self) -> dict[str, Any] | None:
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    return None
                if length <= 0:
                    return None
                try:
                    raw = self.rfile.read(length)
                    data = json.loads(raw)
                except (OSError, ValueError):
                    return None
                return data if isinstance(data, dict) else None

        return _Handler

    def _token_is_valid(self, payload: dict[str, Any]) -> bool:
        """Compara el token del payload ``auth`` con el configurado."""
        auth = payload.get("auth")
        if not isinstance(auth, dict):
            return False
        return auth.get("token") == self._expected_token

    def _dispatch(self, state: GameState) -> None:
        """Invoca el callback del usuario sin tumbar el servidor."""
        if self._on_state is None:
            return
        try:
            self._on_state(state)
        except Exception:
            logger.exception("Error en el callback on_state; el servidor sigue activo")
