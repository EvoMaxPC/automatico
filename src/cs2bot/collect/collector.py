"""Lógica de recolección de frames (testeable sin GUI)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

import cv2  # type: ignore[import-untyped]

from cs2bot.collect import frame_difference
from cs2bot.gsi.server import GSIServer


def _extract_gsi_info(state) -> dict[str, Any] | None:
    """Extrae info mínima de GSI o None si no hay datos."""
    if state is None:
        return None
    # Intentar extraer campos conocidos, con None si faltan
    try:
        map_name = state.map.name if state.map and state.map.name else None
    except Exception:
        map_name = None
    try:
        team = state.player.team if state.player and state.player.team else None
    except Exception:
        team = None
    try:
        health = state.player.state.health if state.player and state.player.state and state.player.state.health is not None else None
    except Exception:
        health = None
    try:
        round_phase = state.round.phase if state.round and state.round.phase else None
    except Exception:
        round_phase = None
    # Si todo es None, considerar que no hay info útil, pero igual devolvemos dict con nulls si hay al menos map o health?
    # Para el caso de menú, map_name será None, pero igual queremos gsi null? Spec dice gsi null o {map, team, health, round_phase} con nulls.
    # Si state existe, devolvemos dict con esos campos (pueden ser null)
    return {"map": map_name, "team": team, "health": health, "round_phase": round_phase}


def _should_save_gsi(state, now: float) -> bool:
    """Determina si se debe guardar según GSI (reciente, vivo, no menú)."""
    if state is None:
        return False
    # Reciente <2s
    try:
        if now - getattr(state, "received_at", now) > 2.0:
            return False
    except Exception:
        return False
    # Vivo health >0 si existe
    try:
        health = state.player.state.health if state.player and state.player.state else None
        if health is not None and health <= 0:
            return False
    except Exception:
        pass
    # No menú: map debe existir con nombre
    try:
        if state.map is None or not getattr(state.map, "name", None):
            return False
    except Exception:
        return False
    return True


def collect_loop(
    capture,
    out_dir: Path,
    interval: float = 0.5,
    min_diff: float = 0.02,
    max_frames: int | None = None,
    max_seconds: float | None = None,
    use_gsi: bool = False,
    gsi_server: GSIServer | None = None,
    emergency=None,
    clock: Callable[[], float] = time.time,
    sleep: Callable[[float], None] = time.sleep,
    start_time: float | None = None,
) -> dict[str, Any]:
    """Bucle principal de recolección (testeable). Devuelve resumen.

    - capture: objeto con .grab() -> np.ndarray
    - out_dir: directorio donde guardar frames y meta.jsonl
    - interval: segundos entre intentos
    - min_diff: umbral de deduplicación
    - max_frames, max_seconds: límites
    - use_gsi: si True, filtra por GSI
    - gsi_server: opcional, si None y use_gsi True intenta no filtrar?
    - emergency: EmergencyStop opcional
    - clock/sleep: inyectables para tests
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "meta.jsonl"
    # Limpiar meta previo si existe (para tests)
    if meta_path.exists():
        try:
            meta_path.unlink()
        except Exception:
            pass

    if start_time is None:
        start_time = clock()

    last_saved: Any = None
    saved = 0
    skipped_dup = 0
    skipped_gsi = 0
    last_progress = start_time
    gsi_warned = False
    gsi_first_seen = None

    # Para gsi warning tracking
    gsi_start = clock()

    with open(meta_path, "w", encoding="utf-8") as meta_file:
        while True:
            now = clock()
            elapsed = now - start_time
            # Parada por tiempo
            if max_seconds is not None and elapsed >= max_seconds:
                break
            if max_frames is not None and saved >= max_frames:
                break
            if emergency is not None and getattr(emergency, "triggered", False):
                break

            # GSI warning si en 10s no llegó payload
            if use_gsi and not gsi_warned:
                if gsi_server is not None:
                    if gsi_server.latest() is not None:
                        gsi_first_seen = now
                    elif now - gsi_start > 10.0:
                        # Avisar una vez
                        gsi_warned = True
                        # El caller se encarga de imprimir, pero podemos loguear
                        pass

            try:
                frame = capture.grab()
            except Exception as exc:
                # Propagar para que el CLI lo maneje con mensaje claro
                raise

            # GSI filtro
            gsi_info: dict[str, Any] | None = None
            if use_gsi:
                state = gsi_server.latest() if gsi_server else None
                now2 = clock()
                if not _should_save_gsi(state, now2):
                    skipped_gsi += 1
                    # No guardar, pero igual esperar intervalo y continuar
                    # Evitar busy loop: dormir
                    # Verificar emergencia durante sleep
                    if emergency is not None:
                        if emergency.wait(timeout=interval):
                            break
                    else:
                        sleep(interval)
                    continue
                # Extraer info para meta
                gsi_info = _extract_gsi_info(state)
            else:
                # Sin GSI, gsi null
                gsi_info = None

            # Deduplicación
            if last_saved is not None:
                try:
                    diff = frame_difference(last_saved, frame)
                except Exception:
                    diff = 1.0
                if diff < min_diff:
                    skipped_dup += 1
                    # No guardar, esperar intervalo
                    if emergency is not None:
                        if emergency.wait(timeout=interval):
                            break
                    else:
                        sleep(interval)
                    continue

            # Guardar
            fname = f"frame_{saved+1:06d}.jpg"
            fpath = out_dir / fname
            # Guardar JPG calidad 95
            try:
                ok = cv2.imwrite(str(fpath), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                if not ok:
                    raise IOError(f"No se pudo guardar {fpath}")
            except Exception as exc:
                raise

            # Meta
            t = now - start_time
            entry = {"file": fname, "t": round(float(t), 3), "gsi": gsi_info}
            meta_file.write(json.dumps(entry, ensure_ascii=False) + "\n")
            meta_file.flush()

            last_saved = frame.copy() if hasattr(frame, "copy") else frame
            saved += 1

            # Progreso periódico cada ~1s
            now3 = clock()
            if now3 - last_progress >= 1.0:
                last_progress = now3
                # El caller puede imprimir, acá solo seguimos

            # Esperar intervalo (interrumpible por emergencia)
            if emergency is not None:
                if emergency.wait(timeout=interval):
                    break
            else:
                sleep(interval)

    return {
        "saved": saved,
        "skipped_dup": skipped_dup,
        "skipped_gsi": skipped_gsi,
        "out_dir": str(out_dir),
        "meta": str(meta_path),
        "gsi_warned": gsi_warned,
    }
