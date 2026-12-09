"""BLOQUE E - merge de datasets."""
from __future__ import annotations
from pathlib import Path
import shutil

def merge_datasets(inputs: list[Path], output: Path) -> dict:
    """Une varios datasets YOLO en uno solo, renumerando."""
    output=Path(output)
    (output/"images"/"train").mkdir(parents=True, exist_ok=True)
    (output/"labels"/"train").mkdir(parents=True, exist_ok=True)
    (output/"images"/"val").mkdir(parents=True, exist_ok=True)
    (output/"labels"/"val").mkdir(parents=True, exist_ok=True)
    total=0
    for inp in inputs:
        inp=Path(inp)
        for split in ("train","val"):
            img_dir=inp/"images"/split
            lbl_dir=inp/"labels"/split
            if not img_dir.exists():
                continue
            for img in sorted(img_dir.glob("*.*")):
                # filter ignored aspect later
                dst_img=output/"images"/split/f"{inp.name}_{img.name}"
                shutil.copy2(img, dst_img)
                # label
                lbl=lbl_dir/(img.stem+".txt")
                if lbl.exists():
                    dst_lbl=output/"labels"/split/f"{inp.name}_{lbl.name}"
                    shutil.copy2(lbl, dst_lbl)
                total+=1
    # dataset.yaml
    yaml_path=output/"dataset.yaml"
    yaml_path.write_text(f"path: {output}\ntrain: images/train\nval: images/val\nnc: 1\nnames: ['player']\n", encoding="utf-8")
    return {"total": total, "output": str(output)}
