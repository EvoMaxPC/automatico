"""Estadísticas del dataset etiquetado."""

from __future__ import annotations

from pathlib import Path

from cs2bot.labeling.store import label_path, list_images
from cs2bot.labeling.yolo_format import parse_label_text, validate_label_text
from cs2bot.vision.classes import CLASS_NAMES


def scan_dataset(src: Path) -> dict:
    """Escanea src recursivamente y devuelve info de imágenes revisadas."""
    src = Path(src)
    # Buscar recursivamente todas las imágenes
    image_exts = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}
    all_images: list[Path] = []
    for p in src.rglob("*"):
        if p.is_file() and p.suffix in image_exts:
            all_images.append(p)
    all_images = sorted(all_images)

    reviewed: list[Path] = []
    unreviewed: list[Path] = []
    boxes_per_class = {i: 0 for i in range(len(CLASS_NAMES))}
    empty_images = 0
    total_boxes = 0

    errors: list[str] = []

    for img in all_images:
        lp = label_path(img)
        if not lp.exists():
            unreviewed.append(img)
            continue
        reviewed.append(img)
        text = lp.read_text(encoding="utf-8")
        # Validar
        errs = validate_label_text(text, len(CLASS_NAMES))
        for e in errs:
            errors.append(f"{lp}:{e}")
        boxes = parse_label_text(text)
        if not boxes:
            empty_images += 1
        for b in boxes:
            if 0 <= b.cls < len(CLASS_NAMES):
                boxes_per_class[b.cls] += 1
                total_boxes += 1

    return {
        "all_images": all_images,
        "reviewed": reviewed,
        "unreviewed": unreviewed,
        "total": len(all_images),
        "reviewed_count": len(reviewed),
        "unreviewed_count": len(unreviewed),
        "boxes_per_class": boxes_per_class,
        "empty_images": empty_images,
        "total_boxes": total_boxes,
        "errors": errors,
    }


def dataset_stats(src: Path | str, classes: str = "two") -> dict:
    """Genera stats y warnings."""
    info = scan_dataset(Path(src))
    warnings: list[str] = []
    if info["reviewed_count"] < 100:
        warnings.append(f"Menos de 100 imágenes revisadas ({info['reviewed_count']})")
    for cls_id, cnt in info["boxes_per_class"].items():
        if cnt < 50:
            warnings.append(f"Clase {CLASS_NAMES[cls_id]} ({cls_id}) tiene menos de 50 cajas ({cnt})")
    if info["reviewed_count"] > 0:
        pct_empty = info["empty_images"] / info["reviewed_count"] * 100
        if pct_empty > 70:
            warnings.append(f"Más de 70% de imágenes vacías ({pct_empty:.1f}%)")
    info["warnings"] = warnings
    if classes == "single":
        # Total unificado como player
        info["player_total"] = sum(info["boxes_per_class"].values())
    return info
