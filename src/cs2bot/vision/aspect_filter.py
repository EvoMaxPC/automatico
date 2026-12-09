"""BLOQUE E - filtro por aspecto."""
from __future__ import annotations
from pathlib import Path

def filter_by_aspect(dataset_dir: Path, min_ar: float = 0.3, max_ar: float = 3.0) -> dict:
    """Elimina cajas con aspect ratio fuera de rango."""
    dataset_dir=Path(dataset_dir)
    removed=0
    kept=0
    for lbl in dataset_dir.rglob("*.txt"):
        if "dataset.yaml" in str(lbl):
            continue
        lines=lbl.read_text(encoding="utf-8").splitlines() if lbl.exists() else []
        new_lines=[]
        for l in lines:
            if not l.strip():
                continue
            parts=l.split()
            if len(parts)>=5:
                try:
                    w=float(parts[3]); h=float(parts[4])
                    ar=w/h if h else 999
                    if min_ar <= ar <= max_ar:
                        new_lines.append(l)
                        kept+=1
                    else:
                        removed+=1
                    continue
                except Exception:
                    pass
            new_lines.append(l); kept+=1
        if len(new_lines)!=len(lines):
            lbl.write_text("\n".join(new_lines)+("\n" if new_lines else ""), encoding="utf-8")
    return {"removed": removed, "kept": kept}
