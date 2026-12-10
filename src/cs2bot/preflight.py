"""Preflight checks - BLOQUE B."""
from __future__ import annotations

import os
import platform
import shutil
import sys
import time
from pathlib import Path
from typing import Callable, List, Dict, Any

from cs2bot.config import AppConfig, PROJECT_ROOT
from cs2bot.agent.calibration import resolve_counts_per_px


def is_current_process_admin() -> bool:
    """True si proceso actual es Administrador/root."""
    try:
        import ctypes
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        pass
    try:
        return os.geteuid() == 0
    except Exception:
        return False

def is_cs2_elevated(cfg: AppConfig) -> bool | None:
    """Detecta si proceso CS2 corre elevado. None si no se pudo determinar."""
    try:
        from cs2bot.safety import _matching_processes
        procs = _matching_processes(cfg.game.process_name)
        if not procs:
            return None
        # heuristic: check if process username is root or has different uid
        for p in procs:
            try:
                # on Windows check via psutil username? hard
                # on Linux check uid
                if hasattr(p, "uids"):
                    uids = p.uids()
                    if uids.real == 0:
                        return True
                # try username
                uname = p.username()
                if uname.lower() in ("root", "administrator"):
                    return True
            except Exception:
                continue
        return False
    except Exception:
        return None

def is_cs2_foreground_check(cfg: AppConfig, focus_check: Callable[[], bool] | None = None) -> bool:
    try:
        from cs2bot.agent.runner import is_cs2_foreground
        return is_cs2_foreground(cfg.game.window_title, focus_check=focus_check)
    except Exception:
        return True

def check_versions() -> Dict[str, str | None]:
    out = {"python": platform.python_version(), "torch": None, "ultralytics": None, "openvino": None}
    try:
        import torch
        out["torch"] = torch.__version__
    except Exception:
        pass
    try:
        import ultralytics
        out["ultralytics"] = getattr(ultralytics, "__version__", "installed")
    except Exception:
        pass
    try:
        import openvino
        out["openvino"] = getattr(openvino, "__version__", "installed")
    except Exception:
        pass
    return out

def run_preflight(
    cfg: AppConfig,
    capture=None,
    gsi_server=None,
    weights_path: Path | None = None,
    focus_check: Callable[[], bool] | None = None,
    is_cs2_running_fn=None,
    cs2_has_insecure_fn=None,
    is_admin_fn=None,
    is_cs2_elevated_fn=None,
    capture_grab_fn=None,
    gsi_latest_fn=None,
    disk_usage_fn=None,
    version_fn=None,
    no_capture: bool = False,
    no_gsi: bool = False,
    gsi_wait_s: float = 5.0,
) -> List[Dict[str, Any]]:
    """Ejecuta 8 checks, retorna lista de {name,status,detail,action}."""
    if is_cs2_running_fn is None:
        from cs2bot.safety import is_cs2_running as _is_running
        is_cs2_running_fn = lambda: _is_running(cfg)
    if cs2_has_insecure_fn is None:
        from cs2bot.safety import cs2_has_insecure_flag as _has
        cs2_has_insecure_fn = lambda: _has(cfg)
    if is_admin_fn is None:
        is_admin_fn = is_current_process_admin
    if is_cs2_elevated_fn is None:
        is_cs2_elevated_fn = lambda: is_cs2_elevated(cfg)
    if version_fn is None:
        version_fn = check_versions

    results: List[Dict[str, Any]] = []

    # 1) CS2 corriendo y con -insecure
    try:
        running = bool(is_cs2_running_fn())
        insecure = bool(cs2_has_insecure_fn()) if running else False
        if running and insecure:
            results.append({"name": "CS2 -insecure", "status": "OK", "detail": f"CS2 corriendo ({cfg.game.process_name}) con -insecure", "action": ""})
        elif running and not insecure:
            results.append({"name": "CS2 -insecure", "status": "FALTA", "detail": "CS2 corriendo SIN -insecure", "action": "Cerrá CS2 y lanzalo con -insecure en servidor local offline"})
        else:
            results.append({"name": "CS2 -insecure", "status": "FALTA", "detail": "CS2 no está corriendo", "action": "Lanzá CS2 con -insecure antes de jugar"})
    except Exception as e:
        results.append({"name": "CS2 -insecure", "status": "ALERTA", "detail": f"Error chequeo: {e}", "action": "Verificar manualmente"})

    # 2) Proceso actual NO es Administrador
    try:
        is_admin = bool(is_admin_fn())
        cs2_elev = is_cs2_elevated_fn()
        if is_admin:
            results.append({"name": "Permisos Admin", "status": "ALERTA", "detail": "Proceso actual es Administrador/root", "action": "Ejecutá como usuario normal; SendInput y foco pueden fallar como Admin"})
        elif cs2_elev is True:
            results.append({"name": "Permisos Admin", "status": "ALERTA", "detail": "CS2 corre elevado (Admin/root) y agente no", "action": "Lanzá ambos con mismos permisos o ambos sin elevar"})
        else:
            results.append({"name": "Permisos Admin", "status": "OK", "detail": "Proceso no es Admin, CS2 no elevado", "action": ""})
    except Exception as e:
        results.append({"name": "Permisos Admin", "status": "ALERTA", "detail": f"Error: {e}", "action": ""})

    # 3) Ventana CS2 al frente
    try:
        fg = is_cs2_foreground_check(cfg, focus_check=focus_check)
        if fg:
            results.append({"name": "Ventana CS2 al frente", "status": "OK", "detail": f"Ventana '{cfg.game.window_title}' al frente", "action": ""})
        else:
            results.append({"name": "Ventana CS2 al frente", "status": "ALERTA", "detail": f"Ventana '{cfg.game.window_title}' NO al frente", "action": f"Poné CS2 al frente; título configurable: {cfg.game.window_title}"})
    except Exception as e:
        results.append({"name": "Ventana CS2 al frente", "status": "ALERTA", "detail": f"Error: {e}", "action": ""})

    # 4) GSI — usa exactamente cs2bot.gsi.server.GSIServer
    if not no_gsi:
        try:
            # Verificar import real primero; si falla => ALERTA No verificable
            try:
                from cs2bot.gsi.server import GSIServer as _GSIServer  # noqa: F401
            except Exception as e:
                results.append({"name": "GSI", "status": "ALERTA", "detail": f"No verificable: {e}", "action": "Revisá instalación GSI"})
                # seguir con el resto de checks pero ya pusimos resultado GSI
                # saltar al siguiente check saltando el bloque (usamos flag)
                _gsi_done = True
            else:
                _gsi_done = False

            if not _gsi_done:
                gsi_data = None
                temp_server = None
                # si no nos pasan server ni fn, intentamos probar puerto levantando temp server
                if gsi_server is None and gsi_latest_fn is None:
                    try:
                        from cs2bot.gsi.server import GSIServer as _ProbeServer
                        temp_server = _ProbeServer(cfg)
                        temp_server.start()
                    except OSError as e:
                        msg = str(e).lower()
                        if "already in use" in msg or "address already in use" in msg or getattr(e, "errno", None) in (98, 48, 10048):
                            results.append({"name": "GSI", "status": "ALERTA", "detail": f"No verificable: puerto en uso ({e})", "action": "Cerrá gsi-listen/run que ya usa el puerto o usa --no-gsi"})
                            _gsi_done = True
                        else:
                            results.append({"name": "GSI", "status": "ALERTA", "detail": f"No verificable: {e}", "action": "Revisá GSI cfg"})
                            _gsi_done = True
                    except Exception as e:
                        results.append({"name": "GSI", "status": "ALERTA", "detail": f"No verificable: {e}", "action": "Revisá GSI cfg"})
                        _gsi_done = True
                    else:
                        gsi_server = temp_server

                if not _gsi_done:
                    try:
                        if gsi_server is not None:
                            deadline = time.monotonic() + gsi_wait_s
                            while time.monotonic() < deadline:
                                try:
                                    cur = gsi_server.latest() if hasattr(gsi_server, "latest") else (gsi_latest_fn() if gsi_latest_fn else None)
                                except Exception:
                                    cur = None
                                if cur is not None:
                                    gsi_data = cur
                                    break
                                time.sleep(0.2)
                            if gsi_data is None and gsi_latest_fn:
                                gsi_data = gsi_latest_fn()
                        else:
                            if gsi_latest_fn:
                                gsi_data = gsi_latest_fn()
                    finally:
                        if temp_server is not None:
                            try:
                                temp_server.stop()
                            except Exception:
                                pass

                    if gsi_data is not None:
                        try:
                            map_name = gsi_data.map.name if gsi_data.map else None
                            map_phase = gsi_data.map.phase if gsi_data.map and hasattr(gsi_data.map, "phase") else (gsi_data.round.phase if gsi_data.round else None)
                            health = gsi_data.player.state.health if gsi_data.player and gsi_data.player.state else None
                            weapon = gsi_data.active_weapon.name if gsi_data.active_weapon else None
                            ammo = gsi_data.active_weapon.ammo_clip if gsi_data.active_weapon else None
                            kills = gsi_data.player.match_stats.get("kills") if gsi_data.player and gsi_data.player.match_stats else None
                            deaths = gsi_data.player.match_stats.get("deaths") if gsi_data.player and gsi_data.player.match_stats else None
                            detail = f"map={map_name} phase={map_phase} health={health} arma={weapon} ammo={ammo} kills={kills} deaths={deaths}"
                        except Exception as e:
                            detail = f"GSI datos recibidos (parse error {e})"
                        expected = getattr(cfg.agent, "expected_map", "de_dust2")
                        if gsi_data.map and gsi_data.map.name and gsi_data.map.name != expected:
                            results.append({"name": "GSI", "status": "ALERTA", "detail": detail + f" (mapa {gsi_data.map.name} != esperado {expected})", "action": f"Cambiá a {expected} o ajustá agent.expected_map"})
                        else:
                            results.append({"name": "GSI", "status": "OK", "detail": detail, "action": ""})
                    else:
                        results.append({"name": "GSI", "status": "FALTA", "detail": "No llegaron datos GSI en 5s", "action": "Revisá gamestate_integration_cs2bot.cfg copiado en game/csgo/cfg y token"})
        except Exception as e:
            # cualquier error no previsto => ALERTA No verificable, nunca FALTA
            results.append({"name": "GSI", "status": "ALERTA", "detail": f"No verificable: {e}", "action": "Revisá GSI cfg"})
    else:
        results.append({"name": "GSI", "status": "OK", "detail": "Omitido por --no-gsi", "action": ""})

    # 5) Config
    try:
        cpx, cpy = resolve_counts_per_px(cfg.agent)
        calib_ok = cpx is not None and cpy is not None
        weights_ok = True
        if weights_path:
            weights_ok = Path(weights_path).exists()
        crosshair_ok = (0 <= cfg.agent.crosshair_xy[0] <= cfg.capture.width and 0 <= cfg.agent.crosshair_xy[1] <= cfg.capture.height)
        size_ok = cfg.capture.width>0 and cfg.capture.height>0
        if not calib_ok:
            results.append({"name": "Config counts_per_px", "status": "FALTA", "detail": "counts_per_px es null y no hay runs/calibration.json", "action": "Ejecutá: python -m cs2bot.main agent-calibrate"})
        elif not weights_ok:
            results.append({"name": "Config weights", "status": "FALTA", "detail": f"weights no existe: {weights_path}", "action": "Verificá ruta models/v1.pt"})
        elif not crosshair_ok or not size_ok:
            results.append({"name": "Config captura", "status": "FALTA", "detail": f"crosshair {cfg.agent.crosshair_xy} fuera de {cfg.capture.width}x{cfg.capture.height}", "action": "Corregí crosshair_xy o capture width/height en config.yaml"})
        else:
            results.append({"name": "Config", "status": "OK", "detail": f"counts_per_px {cpx:.3f},{cpy:.3f} weights {weights_path or 'default'} crosshair {cfg.agent.crosshair_xy} {cfg.capture.width}x{cfg.capture.height}", "action": ""})
    except Exception as e:
        results.append({"name": "Config", "status": "FALTA", "detail": f"Error: {e}", "action": ""})

    # 6) Captura
    if not no_capture:
        try:
            frame = None
            if capture_grab_fn:
                frame = capture_grab_fn()
            elif capture:
                frame = capture.grab()
            else:
                # try to init real capture
                try:
                    from cs2bot.capture.screen import ScreenCapture
                    sc = ScreenCapture(cfg)
                    frame = sc.grab()
                    sc.close()
                except Exception as e:
                    results.append({"name": "Captura", "status": "FALTA", "detail": f"No se pudo capturar: {e}", "action": "Verificá monitor y permisos"})
                    frame = None
            if frame is not None:
                # check size and not black
                try:
                    h,w = frame.shape[0], frame.shape[1]
                    size_ok = (w==cfg.capture.width and h==cfg.capture.height)
                    not_black = float(frame.mean()) > 5.0 or float(frame.std()) > 2.0
                    # save
                    out_path = PROJECT_ROOT / cfg.experiment.output_dir / "preflight" / "frame.jpg"
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        import cv2
                        cv2.imwrite(str(out_path), frame)
                    except Exception:
                        pass
                    if not size_ok:
                        results.append({"name": "Captura", "status": "FALTA", "detail": f"Tamaño {w}x{h} != esperado {cfg.capture.width}x{cfg.capture.height}", "action": "Corregí capture.width/height"})
                    elif not not_black:
                        results.append({"name": "Captura", "status": "FALTA", "detail": "Frame todo negro (CS2 no al frente?)", "action": "Poné CS2 al frente y reintentá"})
                    else:
                        results.append({"name": "Captura", "status": "OK", "detail": f"Frame {w}x{h} guardado en {out_path}", "action": ""})
                except Exception as e:
                    results.append({"name": "Captura", "status": "FALTA", "detail": f"Error frame: {e}", "action": ""})
        except Exception as e:
            results.append({"name": "Captura", "status": "FALTA", "detail": f"Error: {e}", "action": ""})
    else:
        results.append({"name": "Captura", "status": "OK", "detail": "Omitido por --no-capture", "action": ""})

    # 9) Showpos (2s, no FALTA)
    try:
        from pathlib import Path as _P
        enabled = bool(getattr(getattr(cfg, "showpos", None), "enabled", False))
        if not enabled:
            results.append({"name": "Showpos", "status": "OK", "detail": "Deshabilitado (showpos.enabled false)", "action": ""})
        else:
            tpl_path = getattr(cfg.showpos, "template_path", "models/showpos_glyphs.npz")
            tpl_p = _P(tpl_path)
            if not tpl_p.is_absolute():
                tpl_p = PROJECT_ROOT / tpl_p
            if not tpl_p.exists():
                results.append({"name": "Showpos", "status": "ALERTA", "detail": f"Falta plantilla {tpl_p} (ejecutá showpos-learn)", "action": "Generá plantillas con showpos-learn"})
            else:
                # intentar 2s de lectura
                hz = float(getattr(cfg.showpos, "hz", 5.0))
                roi = getattr(cfg.showpos, "roi", [0, 0.22, 0.35, 0.36])
                try:
                    from cs2bot.capture.screen import ScreenCapture as _SC
                    from cs2bot.vision.showpos import ShowposReader
                    cap2 = capture
                    created = False
                    if cap2 is None and not no_capture:
                        try:
                            cap2 = _SC(cfg)
                            created = True
                        except Exception:
                            cap2 = None
                    reader = ShowposReader(template_path=tpl_p, char_step=getattr(cfg.showpos, "char_step", None))
                    ok_n = 0
                    total_n = 0
                    deadline = time.monotonic() + 2.0
                    interval = 1.0 / hz if hz > 0 else 0.5
                    while time.monotonic() < deadline:
                        t0 = time.monotonic()
                        if cap2 is not None:
                            try:
                                grab_fn = capture_grab_fn or (lambda: cap2.grab_roi(roi))  # type: ignore
                                roi_bgr = grab_fn()
                                r = reader.read(roi_bgr, t_monotonic=t0)
                                total_n += 1
                                if r.valid:
                                    ok_n += 1
                            except Exception:
                                total_n += 1
                        else:
                            total_n += 1
                        dt = time.monotonic() - t0
                        sl = interval - dt
                        if sl > 0:
                            time.sleep(sl)
                    if created:
                        try:
                            cap2.close()
                        except Exception:
                            pass
                    pct = (ok_n / total_n * 100) if total_n else 0
                    if pct >= 50:
                        results.append({"name": "Showpos", "status": "OK", "detail": f"{ok_n}/{total_n} válidas {pct:.0f}%", "action": ""})
                    else:
                        results.append({"name": "Showpos", "status": "ALERTA", "detail": f"{ok_n}/{total_n} válidas {pct:.0f}% (<50%)", "action": "Verificá cl_showpos 1 y ROI"})
                except Exception as e:
                    results.append({"name": "Showpos", "status": "ALERTA", "detail": f"Error: {e}", "action": ""})
    except Exception as e:
        results.append({"name": "Showpos", "status": "ALERTA", "detail": f"Error: {e}", "action": ""})

    # 7) Espacio libre
    try:
        free_fn = disk_usage_fn or (lambda p: shutil.disk_usage(str(p)).free)
        free = free_fn(PROJECT_ROOT)
        free_gb = free / (1024**3)
        if free_gb < 2:
            results.append({"name": "Espacio en disco", "status": "ALERTA", "detail": f"{free_gb:.1f} GB libres (<2GB)", "action": "Liberá espacio en disco"})
        else:
            results.append({"name": "Espacio en disco", "status": "OK", "detail": f"{free_gb:.1f} GB libres", "action": ""})
    except Exception:
        results.append({"name": "Espacio en disco", "status": "ALERTA", "detail": "No se pudo chequear", "action": ""})

    # 8) Versiones
    try:
        vers = version_fn()
        detail = f"python {vers.get('python')} torch {vers.get('torch') or 'no'} ultralytics {vers.get('ultralytics') or 'no'} openvino {vers.get('openvino') or 'no'}"
        results.append({"name": "Versiones", "status": "OK", "detail": detail, "action": ""})
    except Exception as e:
        results.append({"name": "Versiones", "status": "OK", "detail": f"Error: {e}", "action": ""})

    return results
