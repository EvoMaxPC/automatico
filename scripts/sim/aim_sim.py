"""BLOQUE D - simulación de puntería."""
from __future__ import annotations
import math

def simulate_aim(err0_px: float = 100.0, aim_gain: float = 0.5, deadzone: float = 5.0, steps: int = 20):
    """Simula convergencia simple: err_{n+1} = err_n*(1-gain) clamped por deadzone."""
    errs=[]
    err=err0_px
    for i in range(steps):
        if abs(err) <= deadzone:
            errs.append(0.0)
            break
        delta = -err * aim_gain
        err += delta
        errs.append(round(err,2))
    return errs

if __name__=="__main__":
    import argparse, json
    ap=argparse.ArgumentParser()
    ap.add_argument("--err0", type=float, default=100)
    ap.add_argument("--gain", type=float, default=0.5)
    ap.add_argument("--out", type=str, default="sim.json")
    a=ap.parse_args()
    res=simulate_aim(a.err0, a.gain)
    print(json.dumps({"errs": res}))
    if a.out:
        from pathlib import Path
        Path(a.out).write_text(json.dumps({"errs": res}, indent=2))
