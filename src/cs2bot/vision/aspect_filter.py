"""BLOQUE E - filtro aspecto reexport."""
from pathlib import Path

from cs2bot.dataset.prepare import filter_by_aspect  # si existe, sino impl local

try:
    from cs2bot.dataset.prepare import filter_by_aspect as _impl
except Exception:
    def _impl(dataset_dir: Path, min_ar: float = 0.5, max_ar: float = 2.5):
        dataset_dir = Path(dataset_dir)
        removed=kept=0
        for lbl in dataset_dir.rglob("*.txt"):
            if lbl.name=="dataset.yaml":
                continue
            lines = lbl.read_text(encoding="utf-8").splitlines() if lbl.exists() else []
            new=[]
            for l in lines:
                if not l.strip(): continue
                p=l.split()
                if len(p)>=5:
                    try:
                        w=float(p[3]); h=float(p[4]); ar=w/h if h else 999
                        if min_ar <= ar <= max_ar:
                            new.append(l); kept+=1
                        else:
                            removed+=1
                        continue
                    except Exception: pass
                new.append(l); kept+=1
            if len(new)!=len(lines):
                lbl.write_text("\n".join(new)+("\n" if new else ""), encoding="utf-8")
        return {"removed": removed, "kept": kept}
    filter_by_aspect = _impl
