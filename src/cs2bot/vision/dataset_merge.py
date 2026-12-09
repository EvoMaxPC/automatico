"""BLOQUE E - dataset-merge con prefijo por origen, sin tocar fuentes."""
from __future__ import annotations

from pathlib import Path
import shutil


def merge_datasets(inputs: list[Path], output: Path) -> dict:
    output = Path(output)
    (output / "images" / "train").mkdir(parents=True, exist_ok=True)
    (output / "labels" / "train").mkdir(parents=True, exist_ok=True)
    (output / "images" / "val").mkdir(parents=True, exist_ok=True)
    (output / "labels" / "val").mkdir(parents=True, exist_ok=True)
    total = 0
    for inp in inputs:
        inp = Path(inp)
        prefix = inp.name  # prefijo por origen
        for split in ("train", "val"):
            img_dir = inp / "images" / split
            lbl_dir = inp / "labels" / split
            if not img_dir.exists():
                continue
            for img in sorted(img_dir.glob("*.*")):
                if img.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                    continue
                dst_img = output / "images" / split / f"{prefix}_{img.name}"
                shutil.copy2(img, dst_img)
                lbl = lbl_dir / (img.stem + ".txt")
                if lbl.exists():
                    dst_lbl = output / "labels" / split / f"{prefix}_{lbl.name}"
                    shutil.copy2(lbl, dst_lbl)
                total += 1
    yaml_path = output / "dataset.yaml"
    yaml_path.write_text(f"path: {output}\ntrain: images/train\nval: images/val\nnc: 1\nnames: ['player']\n", encoding="utf-8")
    return {"total": total, "output": str(output)}
