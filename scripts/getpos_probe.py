#!/usr/bin/env python3
"""Probe CLI getpos sin presionar teclas (offset)."""
import argparse
import time
from pathlib import Path
import sys

def main():
    p = argparse.ArgumentParser(prog="getpos-probe")
    p.add_argument("--seconds", type=float, default=20.0)
    p.add_argument("--config", type=str, default="config/config.yaml")
    p.add_argument("--log", action="store_true", help="usar console.log real")
    p.add_argument("--delay", action="store_true", help="mostrar delay estimado console.log - lectura (1s esperado)")
    args = p.parse_args()

    from cs2bot.config import load_config
    cfg = load_config(Path(args.config))
    from cs2bot.vision.getpos import GetposReader, GetposTracker, resolve_getpos_log_path
    log_path_cfg = getattr(cfg.getpos, "log_path", "") or ""
    if log_path_cfg:
        gp_path = Path(log_path_cfg)
    else:
        try:
            gp_path = resolve_getpos_log_path("")
        except Exception as e:
            print(f"getpos autodetect fallo: {e}")
            if sys.platform != "win32":
                print("En Linux prueba --log con log_path configurado o crea tmp log.")
            sys.exit(1)

    print(f"getpos-probe escuchando {args.seconds}s en {gp_path} (no presiona teclas)")
    if args.delay:
        print("Modo --delay: imprimiendo t - t_first_seen (latencia aparente console.log ~1s)")
    reader = GetposReader(log_path=gp_path)
    tracker = GetposTracker(max_speed=getattr(cfg.getpos, "max_speed", 350.0), max_age_s=getattr(cfg.getpos, "max_age_s", 2.0))
    t_end = time.monotonic() + args.seconds
    poll_hz = float(getattr(cfg.getpos, "poll_hz", 20.0))
    interval = 1.0 / poll_hz if poll_hz > 0 else 0.05
    total = 0
    valid = 0
    prev_t = None
    dts: list[float] = []
    while time.monotonic() < t_end:
        now = time.monotonic()
        r = reader.read()
        if r is not None:
            total += 1
            cur_off = getattr(r, "_offset_end", reader.last_offset)
            dt = (r.t_first_seen - prev_t) if prev_t is not None else 0.0
            if prev_t is not None:
                dts.append(dt)
            prev_t = r.t_first_seen
            st = tracker.update(r, now)
            if st.pos_valid:
                valid += 1
            delay_str = ""
            if args.delay:
                try:
                    delay = now - r.t_first_seen
                    delay_str = f" delay={delay:.3f}s"
                except Exception:
                    pass
            print(f"[{now:.2f}] {r.line_raw} -> ({r.x:.1f},{r.y:.1f},{r.z:.1f}) yaw={r.yaw:.1f} valid={st.pos_valid} age={st.pos_age_s:.2f} off={cur_off} dt={dt:.3f}s{delay_str}")
        else:
            tracker.update(None, now)
        time.sleep(interval)
    hz_eff = total / args.seconds if args.seconds > 0 else 0
    dt_avg = sum(dts)/len(dts) if dts else 0.0
    print(f"leidas={total} Hz efectivo={hz_eff:.2f} Δt promedio={dt_avg:.3f}s validas={valid} descartadas_por_edad={tracker.discarded_old}")
    print("getpos-probe no presiono teclas.")

if __name__ == "__main__":
    main()
