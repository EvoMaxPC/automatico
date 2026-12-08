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


def _dest_stem(img: Path, src: Path) -> str:
    """Nombre destino prefijado con sesión: <carpeta_sesion>_<stem>."""
    try:
        rel = img.parent.relative_to(src)
        prefix = "_".join(rel.parts)
    except Exception:
        try:
            rel = img.parent.resolve().relative_to(src.resolve())
            prefix = "_".join(rel.parts)
        except Exception:
            prefix = img.parent.name if img.parent != src else ""
    if prefix:
        return f"{prefix}_{img.stem}"
    return img.stem


def _compute_split_boxes(images: list[Path], classes: str) -> tuple[dict[int, int], int]:
    """Cuenta cajas por clase para un split, aplicando unificación/dedup si single."""
    if classes == "single":
        boxes_per_class: dict[int, int] = {0: 0}
    else:
        boxes_per_class = {i: 0 for i in range(len(CLASS_NAMES))}
        if 0 not in boxes_per_class:
            boxes_per_class[0] = 0
        if 1 not in boxes_per_class:
            boxes_per_class[1] = 0
    dedup_removed = 0
    for img in images:
        lp = img.with_suffix(".txt")
        if not lp.exists():
            continue
        text = lp.read_text(encoding="utf-8")
        boxes = parse_label_text(text)
        if classes == "single":
            unified = [Box(cls=0, cx=b.cx, cy=b.cy, w=b.w, h=b.h) for b in boxes]
            filtered, removed = _deduplicate_boxes(unified, iou_thresh=0.9)
            dedup_removed += removed
            for b in filtered:
                boxes_per_class[0] = boxes_per_class.get(0, 0) + 1
        else:
            for b in boxes:
                boxes_per_class[b.cls] = boxes_per_class.get(b.cls, 0) + 1
    return boxes_per_class, dedup_removed


def _group_into_blocks(reviewed: list[Path], block_size: int) -> list[list[Path]]:
    """Agrupa imágenes revisadas consecutivas por sesión en bloques."""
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

    info = scan_dataset(src)
    if info["errors"]:
        return {"errors": info["errors"], "created": False}

    reviewed = sorted(info["reviewed"])
    if not reviewed:
        return {"errors": ["No hay imágenes revisadas"], "created": False}

    if classes not in ("two", "single"):
        raise ValueError(f"classes debe ser 'two' o 'single', recibido '{classes}'")

    assert_not_steamapps(out)

    # --force: solo si out ya es dataset previo (contiene dataset.yaml)
    if out.exists() and any(out.iterdir()):
        if not force and not dry_run:
            raise FileExistsError(f"Salida {out} ya existe y no está vacía (usá --force)")
        if force and not dry_run:
            ds_yaml = out / "dataset.yaml"
            if not ds_yaml.is_file():
                raise FileExistsError(
                    f"Salida {out} ya existe y no contiene dataset.yaml (no es un dataset previo). "
                    f"Borrado rechazado para evitar pérdida de datos. Eliminá manualmente o elegí otro --out."
                )
            for p in [out / "images", out / "labels"]:
                if p.exists():
                    shutil.rmtree(p)
            if ds_yaml.exists():
                ds_yaml.unlink()

    blocks = _group_into_blocks(reviewed, block_size)
    if not blocks:
        return {"errors": ["No se pudieron formar bloques"], "created": False}

    rng = random.Random(seed)
    indices = list(range(len(blocks)))
    rng.shuffle(indices)

    num_val = int(len(blocks) * val_fraction)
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

    # Detección de colisiones de nombres prefijados (antes de escribir)
    seen: dict[str, Path] = {}
    for img in train_images + val_images:
        stem = _dest_stem(img, src)
        if stem in seen:
            raise ValueError(
                f"Colisión de nombres de destino: '{stem}' generado desde '{seen[stem]}' y '{img}'. "
                f"Dos imágenes distintas colisionan tras prefijar con sesión."
            )
        seen[stem] = img

    train_boxes_per_class, train_dedup = _compute_split_boxes(train_images, classes)
    val_boxes_per_class, val_dedup = _compute_split_boxes(val_images, classes)
    dedup_total = train_dedup + val_dedup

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
            "classes": classes,
            "dedup_removed": dedup_total,
            "train_boxes_per_class": train_boxes_per_class,
            "val_boxes_per_class": val_boxes_per_class,
            "train_dedup": train_dedup,
            "val_dedup": val_dedup,
        }

    (out / "images" / "train").mkdir(parents=True, exist_ok=True)
    (out / "images" / "val").mkdir(parents=True, exist_ok=True)
    (out / "labels" / "train").mkdir(parents=True, exist_ok=True)
    (out / "labels" / "val").mkdir(parents=True, exist_ok=True)

    dedup_written = 0

    def copy_set(images: list[Path], split: str):
        nonlocal dedup_written
        seen_in_split: set[str] = set()
        for img in images:
            dest_stem = _dest_stem(img, src)
            if dest_stem in seen_in_split:
                raise ValueError(f"Colisión de nombres de destino en {split}: '{dest_stem}'")
            seen_in_split.add(dest_stem)
            dest_img = out / "images" / split / f"{dest_stem}{img.suffix}"
            dest_lbl = out / "labels" / split / f"{dest_stem}.txt"
            if dest_img.exists() or dest_lbl.exists():
                raise FileExistsError(
                    f"Colisión: destino ya existe '{dest_img}' o '{dest_lbl}' al copiar '{img}'. "
                    f"No se sobrescribe en silencio."
                )
            shutil.copy2(str(img), str(dest_img))
            lp = img.with_suffix(".txt")
            if lp.exists():
                if classes == "single":
                    text = lp.read_text(encoding="utf-8")
                    boxes = parse_label_text(text)
                    unified = [Box(cls=0, cx=b.cx, cy=b.cy, w=b.w, h=b.h) for b in boxes]
                    filtered, removed = _deduplicate_boxes(unified, iou_thresh=0.9)
                    dedup_written += removed
                    dest_lbl.write_text(serialize_boxes(filtered), encoding="utf-8", newline="\n")
                else:
                    shutil.copy2(str(lp), str(dest_lbl))
            else:
                dest_lbl.write_text("", encoding="utf-8", newline="\n")

    copy_set(train_images, "train")
    copy_set(val_images, "val")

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
    with open(out / "dataset.yaml", "w", encoding="utf-8", newline="\n") as f:
        yaml.safe_dump(yaml_content, f, sort_keys=False, allow_unicode=True)

    train_img_disk = list((out / "images" / "train").glob("*"))
    train_lbl_disk = list((out / "labels" / "train").glob("*"))
    val_img_disk = list((out / "images" / "val").glob("*"))
    val_lbl_disk = list((out / "labels" / "val").glob("*"))

    train_img_disk = [p for p in train_img_disk if p.is_file()]
    train_lbl_disk = [p for p in train_lbl_disk if p.is_file()]
    val_img_disk = [p for p in val_img_disk if p.is_file()]
    val_lbl_disk = [p for p in val_lbl_disk if p.is_file()]

    if len(train_img_disk) != len(train_images):
        raise RuntimeError(
            f"Verificación falló: train imágenes en disco {len(train_img_disk)} != esperado {len(train_images)}"
        )
    if len(train_lbl_disk) != len(train_images):
        raise RuntimeError(
            f"Verificación falló: train etiquetas en disco {len(train_lbl_disk)} != esperado {len(train_images)}"
        )
    if len(val_img_disk) != len(val_images):
        raise RuntimeError(
            f"Verificación falló: val imágenes en disco {len(val_img_disk)} != esperado {len(val_images)}"
        )
    if len(val_lbl_disk) != len(val_images):
        raise RuntimeError(
            f"Verificación falló: val etiquetas en disco {len(val_lbl_disk)} != esperado {len(val_images)}"
        )

    train_stems = {p.stem for p in train_img_disk}
    val_stems = {p.stem for p in val_img_disk}
    overlap = train_stems & val_stems
    if overlap:
        raise RuntimeError(f"Verificación falló: nombres duplicados entre train y val: {sorted(list(overlap))[:10]}")

    train_lbl_stems = {p.stem for p in train_lbl_disk}
    val_lbl_stems = {p.stem for p in val_lbl_disk}
    if train_stems != train_lbl_stems:
        raise RuntimeError(f"Verificación falló: train imágenes y etiquetas no coinciden en nombres")
    if val_stems != val_lbl_stems:
        raise RuntimeError(f"Verificación falló: val imágenes y etiquetas no coinciden en nombres")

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
        "dedup_removed": dedup_written,
        "classes": classes,
        "train_boxes_per_class": train_boxes_per_class,
        "val_boxes_per_class": val_boxes_per_class,
        "train_on_disk": len(train_img_disk),
        "val_on_disk": len(val_img_disk),
        "train_labels_on_disk": len(train_lbl_disk),
        "val_labels_on_disk": len(val_lbl_disk),
    }
