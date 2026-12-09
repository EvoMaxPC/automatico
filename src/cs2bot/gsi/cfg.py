"""Generación del archivo .cfg de Game State Integration (GSI).

Valve documenta GSI como el mecanismo oficial para exponer el estado del
juego. cs2bot NUNCA escribe dentro de la carpeta del juego: genera el .cfg
en una carpeta de salida del proyecto y el usuario lo copia manualmente.
"""

from __future__ import annotations

from pathlib import Path

from cs2bot.config import PROJECT_ROOT, AppConfig
from cs2bot.safety import assert_not_steamapps

GSI_CFG_FILENAME = "gamestate_integration_cs2bot.cfg"

# Formato KeyValues de Valve. La clave raíz es el nombre de la integración.
_CFG_TEMPLATE = '''"cs2bot"
{{
    "uri" "http://{host}:{port}"
    "timeout" "5.0"
    "buffer" "0.1"
    "throttle" "0.1"
    "heartbeat" "10.0"
    "auth"
    {{
        "token" "{token}"
    }}
    "data"
    {{
        "provider" "1"
        "map" "1"
        "round" "1"
        "player_id" "1"
        "player_state" "1"
        "player_weapons" "1"
        "player_match_stats" "1"
        "player_position" "1"
        "player_forward" "1"
    }}
}}
'''


def render_gsi_cfg(config: AppConfig) -> str:
    """Devuelve el contenido KeyValues del archivo de integración GSI."""
    return _CFG_TEMPLATE.format(
        host=config.gsi.host,
        port=config.gsi.port,
        token=config.gsi.auth_token,
    )


def write_gsi_cfg(config: AppConfig, output_dir: Path | None = None) -> Path:
    """Escribe ``gamestate_integration_cs2bot.cfg`` y devuelve su ruta.

    ``output_dir`` por defecto es la carpeta ``experiment.output_dir`` del
    proyecto. Se niega a escribir si la ruta contiene ``steamapps``
    (protección: nunca se escribe dentro de la instalación del juego).
    """
    target = (
        Path(output_dir)
        if output_dir is not None
        else PROJECT_ROOT / config.experiment.output_dir
    )
    assert_not_steamapps(target)

    target.mkdir(parents=True, exist_ok=True)
    cfg_path = target / GSI_CFG_FILENAME
    # Escribir con \\n puro (ASCII) para evitar CRLF en Windows
    cfg_path.write_bytes(render_gsi_cfg(config).encode("utf-8"))
    return cfg_path
