"""BLOQUE C - sesión con paste_me.txt."""
from __future__ import annotations
from pathlib import Path
import time

def run_session(cfg, output_base: Path, name: str = "session", gsi_cfg_path: Path | None = None, match_cfg_dir: Path | None = None, clock=None) -> Path:
    """Genera output_base/name con paste_me.txt con instrucciones GSI + match cfg."""
    import datetime
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(output_base) / f"{ts}_{name}"
    out.mkdir(parents=True, exist_ok=True)
    paste = out / "paste_me.txt"
    # contenido: instrucciones para copiar a consola
    lines = []
    lines.append(f"# Sesión {name} {ts}")
    lines.append(f"# Mapa esperado: {getattr(cfg.agent, 'expected_map', 'de_dust2')}")
    lines.append("")
    lines.append("# 1) GSI: copiar gamestate_integration_cs2bot.cfg a:")
    lines.append("#    <Steam>/steamapps/common/Counter-Strike Global Offensive/game/csgo/cfg/")
    lines.append("exec cs2bot_pre")
    lines.append(f"map {getattr(cfg.agent, 'expected_map', 'de_dust2')}")
    lines.append("exec cs2bot_match")
    lines.append("")
    lines.append("# 2) Luego en el juego:")
    lines.append("bot_kick; mp_restartgame 1")
    lines.append("")
    lines.append(f"# output: {out}")
    if gsi_cfg_path:
        lines.append(f"# gsi cfg generado: {gsi_cfg_path}")
    if match_cfg_dir:
        lines.append(f"# match cfg: {match_cfg_dir}")
    # advertencia: nunca escribe en steamapps
    paste.write_text("\n".join(lines)+"\n", encoding="utf-8")
    # también crear log placeholder
    (out / "README.md").write_text(f"# {name}\nPaste generado\n", encoding="utf-8")
    return out
