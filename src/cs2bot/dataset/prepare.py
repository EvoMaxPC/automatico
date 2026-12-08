"""Preparación de dataset YOLO con split por bloques."""

from __future__ import annotations

import random
import shutil
from pathlib import Path

import yaml

from cs2bot.dataset.stats import scan_dataset
from cs2bot.safety import assert_not_steamapps
from cs2bot.vision.classes import CLASS_NAMES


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

    def copy_set(images: list[Path], split: str):
        for img in images:
            # Copiar imagen
            dest_img = out / "images" / split / img.name
            shutil.copy2(str(img), str(dest_img))
            # Copiar label
            lp = img.with_suffix(".txt")
            dest_lbl = out / "labels" / split / (img.stem + ".txt")
            if lp.exists():
                shutil.copy2(str(lp), str(dest_lbl))
            else:
                # No debería pasar porque solo usamos revisadas, pero por si acaso crear vacío
                dest_lbl.write_text("", encoding="utf-8")

    copy_set(train_images, "train")
    copy_set(val_images, "val")

    # Escribir dataset.yaml
    yaml_content = {
        "path": str(out.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {i: name for i, name in enumerate(CLASS_NAMES)},
        "nc": len(CLASS_NAMES),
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
    }
