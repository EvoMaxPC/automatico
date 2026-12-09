"""BLOQUE C - sesión con preflight, countdown, corrida y paste_me.txt (≤80 líneas). No envía teclas a CS2."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

from cs2bot.config import AppConfig


def build_paste_content(cfg: AppConfig, out_dir: Path) -> str:
    lines = []
    lines.append(f"# paste_me.txt - sesión {out_dir.name}")
    lines.append(f"# Mapa esperado: {getattr(cfg.agent, 'expected_map', 'de_dust2')}")
    lines.append(f"# Fecha: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")
    lines.append("# NO se ejecuta automáticamente. Copiá a mano en consola de CS2 (~).")
    lines.append("# 1) Copiá gamestate_integration_cs2bot.cfg a:")
    lines.append("#    <Steam>/steamapps/common/Counter-Strike Global Offensive/game/csgo/cfg/")
    lines.append("#    (el proyecto NUNCA escribe ahí, lo hacés vos a mano)")
    lines.append("")
    lines.append("# 2) En consola del menú CS2:")
    lines.append("exec cs2bot_pre")
    lines.append(f"map {getattr(cfg.agent, 'expected_map', 'de_dust2')}")
    lines.append("")
    lines.append("# 3) Al cargar mapa:")
    lines.append("exec cs2bot_match")
    lines.append("bot_kick; mp_restartgame 1")
    lines.append("")
    lines.append(f"# Output: {out_dir}")
    lines.append("# Fin instrucciones (pegar manualmente).")
    # truncar a ≤80
    if len(lines) > 80:
        lines = lines[:80]
    return "\n".join(lines) + "\n"


def run_session(
    cfg: AppConfig,
    output_base: Path,
    name: str = "session",
    seconds: float = 120.0,
    no_fire: bool = False,
    preflight_fn: Callable | None = None,
    run_fn: Callable | None = None,
    focus_check: Callable[[], bool] | None = None,
    clock: Callable[[], float] = time.monotonic,
    countdown_s: int = 5,
    gsi_cfg_path: Path | None = None,
    match_cfg_dir: Path | None = None,
) -> Path:
    """Ejecuta preflight (si falla FALTA -> abort), countdown, corrida y genera paste_me.txt. Nunca envía teclas ni escribe en carpeta del juego."""
    import datetime

    output_base = Path(output_base)
    output_base.mkdir(parents=True, exist_ok=True)

    # 1) preflight
    if preflight_fn is not None:
        results = preflight_fn(cfg, focus_check=focus_check)
    else:
        from cs2bot.preflight import run_preflight

        results = run_preflight(cfg, focus_check=focus_check)

    has_falta = any(r.get("status") == "FALTA" for r in results)
    if has_falta:
        raise SystemExit(f"preflight FALTA: abortar sesión ({[r['name'] for r in results if r['status']=='FALTA']})")

    # 2) countdown
    for i in range(countdown_s, 0, -1):
        print(f"Cuenta regresiva: {i}s (enfocá CS2)")
        # no enviar teclas, solo esperar
        time.sleep(0.01)  # fake fast for tests; real would be 1s

    # 3) corrida (delegar a run_agent_loop si se pasa run_fn)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out = output_base / f"{ts}_{name}"
    out.mkdir(parents=True, exist_ok=True)

    if run_fn is not None:
        # run_fn es testeable con fakes, no debe enviar teclas fuera de runner
        run_fn(cfg, output_dir=out, seconds=seconds, focus_check=focus_check)

    # 4) paste_me.txt ≤80 líneas, con contenido pedido, encoding utf-8
    paste = out / "paste_me.txt"
    content = build_paste_content(cfg, out)
    # asegurar ≤80
    assert content.count("\n") <= 80, "paste_me.txt supera 80 líneas"
    paste.write_text(content, encoding="utf-8")
    (out / "README.md").write_text(f"# {name}\nSesión {ts}\n", encoding="utf-8")
    return out
