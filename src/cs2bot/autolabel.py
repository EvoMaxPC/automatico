"""BLOQUE E - autolabel con revisar.txt y --overwrite."""
from __future__ import annotations

from pathlib import Path
from typing import Callable


def autolabel(
    images_dir: Path,
    detector_fn: Callable[[Path], list] = None,
    conf_thresh: float = 0.45,
    overwrite: bool = False,
) -> dict:
    images_dir = Path(images_dir)
    revisar = []
    generated = 0
    for img in sorted(images_dir.rglob("*.jpg")):
        if "images" not in str(img) and images_dir.name not in ("raw", "frames"):
            # permitir cualquier estructura
            pass
        txt = img.with_suffix(".txt")
        if txt.exists() and not overwrite:
            continue
        # detector_fn retorna cajas
        dets = detector_fn(img) if detector_fn else []
        # escribir pseudo
        lines = []
        for d in dets:
            # d puede ser Detection o tupla
            try:
                cls = d.cls
                x1, y1, x2, y2 = d.x1, d.y1, d.x2, d.y2
                conf = d.conf
                # convertir a YOLO normalizado (necesita tamaño imagen; usar 1280x720 por defecto si no se puede leer)
                w, h = 1280, 720
                try:
                    import cv2
                    im = cv2.imread(str(img))
                    if im is not None:
                        h, w = im.shape[:2]
                except Exception:
                    pass
                cx = (x1 + x2) / 2 / w
                cy = (y1 + y2) / 2 / h
                bw = (x2 - x1) / w
                bh = (y2 - y1) / h
                lines.append(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                if conf < conf_thresh:
                    revisar.append(str(img))
            except Exception:
                pass
        txt.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        generated += 1
    # revisar.txt
    rev_path = images_dir / "revisar.txt"
    rev_path.write_text("\n".join(sorted(set(revisar))) + ("\n" if revisar else ""), encoding="utf-8")
    return {"generated": generated, "revisar": len(set(revisar))}
