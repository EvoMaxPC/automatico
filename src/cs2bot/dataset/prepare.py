"""Preparación de dataset YOLO con split por bloques."""

from __future__ import annotations

import random
import shutil
from pathlib import Path

import yaml

from cs2bot.dataset.stats import scan_dataset
from cs2bot.labeling.yolo_format import Box, parse_label_text, serialize_boxes
from cs2bot.safety import assert_not_steamapps
from cs2bot.vision.classes import CLASS_NAMES


def _iou_box(a: Box, b: Box) -> float:
    """IoU entre dos cajas normalizadas (cx,cy,w,h)."""
    # Convertir a x1,y1,x2,y2
    ax1 = a.cx - a.w / 2.0
    ay1 = a.cy - a.h / 2.0
    ax2 = a.cx + a.w / 2.0
    ay2 = a.cy + a.h / 2.0
    bx1 = b.cx - b.w / 2.0
    by1 = b.cy - b.h / 2.0
    bx2 = b.cx + b.w / 2.0
    by2 = b.cy + b.h / 2.0
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter = inter_w * inter_h
    area_a = a.w * a.h
    area_b = b.w * b.h
    union = area_a + area_b - inter
    if union <= 0:
        return 0.0
    return inter / union


def _deduplicate_boxes(boxes: list[Box], iou_thresh: float = 0.9) -> tuple[list[Box], int]:
    """Elimina duplicados con IoU > thresh. Devuelve (filtradas, eliminadas)."""
    if len(boxes) <= 1:
        return boxes, 0
    # Ordenar para determinismo: por clase y posición
    # Mantener orden original pero chequear duplicados
    kept: list[Box] = []
    removed = 0
    for b in boxes:
        duplicate = False
        for k in kept:
            if _iou_box(b, k) > iou_thresh:
                duplicate = True
                break
        if duplicate:
            removed += 1
        else:
            kept.append(b)
    return kept, removed


def _group_into_blocks(reviewed: list[Path], block_size: int) -> list[list[Path]]:
    """Agrupa imágenes revisadas consecutivas por sesión en bloques."""
    # Primero agrupar por sesión: directorio padre de las imágenes (la carpeta de sesión)
    # Asumimos que cada sesión es un directorio distinto bajo src, ej data/frames/20240101_120000/
    # Si hay múltiples sesiones, agrupamos por directorio y ordenamos dentro.
    # Para simplificar, ordenamos todas las revisadas y luego cortamos en bloques de block_size,
    # pero asegurando que bloques no crucen sesiones? El spec dice "Agrupá frames consecutivos de cada sesión en bloques"
    # Entonces debemos agrupar por sesión primero.
    from collections import defaultdict

    by_session: dict[Path, list[Path]] = defaultdict(list)
    for img in reviewed:
        by_session[img.parent].append(img)

    blocks: list[list[Path]] = []
    for session_dir in sorted(by_session.keys()):
        imgs = sorted(by_session[session_dir])
        for i in range(0, len(imgs), block_size):
            block = imgs[i : i + block_size]
            if block:
                blocks.append(block)
    return blocks


def prepare_dataset(
    src: Path | str,
    out: Path | str,
    val_fraction: float = 0.2,
    block_size: int = 20,
    seed: int = 0,
    dry_run: bool = False,
    force: bool = False,
    classes: str = "two",
) -> dict:
    """Prepara dataset YOLO. Devuelve info del split."""
    src = Path(src)
    out = Path(out)

    # Validar src
    info = scan_dataset(src)
    if info["errors"]:
        # No crear nada, devolver errores
        return {"errors": info["errors"], "created": False}

    reviewed = sorted(info["reviewed"])
    if not reviewed:
        return {"errors": ["No hay imágenes revisadas"], "created": False}

    if classes not in ("two", "single"):
        raise ValueError(f"classes debe ser 'two' o 'single', recibido '{classes}'")

    # Chequear out no vacío salvo --force
    if out.exists() and any(out.iterdir()) and not force and not dry_run:
        raise FileExistsError(f"Salida {out} ya existe y no está vacía (usá --force)")

    assert_not_steamapps(out)

    # Agrupar en bloques
    blocks = _group_into_blocks(reviewed, block_size)
    if not blocks:
        return {"errors": ["No se pudieron formar bloques"], "created": False}

    # Garantizar val no vacío si hay al menos 2 bloques
    # Asignación determinista con seed
    rng = random.Random(seed)
    # Para determinismo, barajar índices
    indices = list(range(len(blocks)))
    rng.shuffle(indices)

    num_val = int(len(blocks) * val_fraction)
    # Garantizar al menos 1 bloque en val si hay >=2 bloques y val_fraction>0, y al menos 1 en train
    if len(blocks) >= 2:
        if num_val == 0 and val_fraction > 0:
            num_val = 1
        if num_val >= len(blocks):
            num_val = len(blocks) - 1

    val_indices = set(indices[:num_val])
    train_blocks = [b for i, b in enumerate(blocks) if i not in val_indices]
    val_blocks = [b for i, b in enumerate(blocks) if i in val_indices]

    train_images = [img for block in train_blocks for img in block]
    val_images = [img for block in val_blocks for img in block]

    if dry_run:
        return {
            "train": len(train_images),
            "val": len(val_images),
            "blocks": len(blocks),
            "val_blocks": len(val_blocks),
            "train_blocks": len(train_blocks),
            "reviewed": len(reviewed),
            "errors": [],
            "created": False,
            "warnings": info.get("warnings", []),
        }

    # Crear estructura out
    (out / "images" / "train").mkdir(parents=True, exist_ok=True)
    (out / "images" / "val").mkdir(parents=True, exist_ok=True)
    (out / "labels" / "train").mkdir(parents=True, exist_ok=True)
    (out / "labels" / "val").mkdir(parents=True, exist_ok=True)

    dedup_total = 0

    def copy_set(images: list[Path], split: str):
        nonlocal dedup_total
        for img in images:
            # Copiar imagen
            dest_img = out / "images" / split / img.name
            shutil.copy2(str(img), str(dest_img))
            # Copiar label con posible conversión a single
            lp = img.with_suffix(".txt")
            dest_lbl = out / "labels" / split / (img.stem + ".txt")
            if lp.exists():
                if classes == "single":
                    text = lp.read_text(encoding="utf-8")
                    boxes = parse_label_text(text)
                    # Unificar a clase 0
                    unified = [Box(cls=0, cx=b.cx, cy=b.cy, w=b.w, h=b.h) for b in boxes]
                    # Deduplicar IoU >0.9
                    filtered, removed = _deduplicate_boxes(unified, iou_thresh=0.9)
                    dedup_total += removed
                    dest_lbl.write_text(serialize_boxes(filtered), encoding="utf-8", newline="\n")
                else:
                    shutil.copy2(str(lp), str(dest_lbl))
            else:
                dest_lbl.write_text("", encoding="utf-8", newline="\n")

    copy_set(train_images, "train")
    copy_set(val_images, "val")

    # Escribir dataset.yaml
    if classes == "single":
        names = {0: "player"}
        nc = 1
    else:
        names = {i: name for i, name in enumerate(CLASS_NAMES)}
        nc = len(CLASS_NAMES)
    yaml_content = {
        "path": str(out.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": names,
        "nc": nc,
    }
    # Usar yaml safe_dump
    with open(out / "dataset.yaml", "w", encoding="utf-8", newline="\n") as f:
        yaml.safe_dump(yaml_content, f, sort_keys=False, allow_unicode=True)

    return {
        "train": len(train_images),
        "val": len(val_images),
        "blocks": len(blocks),
        "val_blocks": len(val_blocks),
        "train_blocks": len(train_blocks),
        "reviewed": len(reviewed),
        "errors": [],
        "created": True,
        "warnings": info.get("warnings", []),
        "out": str(out),
        "dedup_removed": dedup_total,
        "classes": classes,
    }
