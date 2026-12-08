"""Persistencia de etiquetas YOLO junto a imágenes."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from cs2bot.labeling.yolo_format import Box, parse_label_text, serialize_boxes

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}


def list_images(directory: Path | str) -> list[Path]:
    """Lista imágenes ordenadas en un directorio (no recursivo)."""
    p = Path(directory)
    if not p.exists():
        return []
    files = [f for f in p.iterdir() if f.is_file() and f.suffix in IMAGE_EXTS]
    return sorted(files)


def label_path(image_path: Path | str) -> Path:
    """Devuelve el .txt correspondiente a una imagen (mismo nombre)."""
    p = Path(image_path)
    return p.with_suffix(".txt")


def is_reviewed(image_path: Path | str) -> bool:
    """True si existe .txt (vacío cuenta como revisada sin jugadores)."""
    return label_path(image_path).exists()


def load_boxes(image_path: Path | str) -> list[Box]:
    """Carga cajas desde el .txt al lado de la imagen. Si no existe, lista vacía."""
    lp = label_path(image_path)
    if not lp.exists():
        return []
    text = lp.read_text(encoding="utf-8")
    return parse_label_text(text)


def save_boxes(image_path: Path | str, boxes: list[Box]) -> None:
    """Guarda cajas de forma atómica (temp + rename)."""
    lp = label_path(image_path)
    text = serialize_boxes(boxes)
    # Escritura atómica
    lp.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=str(lp.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        # En Windows, replace es atómico si existe
        Path(tmp_path).replace(lp)
    finally:
        # Si quedó temp sin renombrar, limpiarlo
        try:
            Path(tmp_path).unlink(missing_ok=True)
        except Exception:
            pass


def progress(directory: Path | str) -> tuple[int, int, int]:
    """Devuelve (revisadas, total, total_cajas)."""
    imgs = list_images(directory)
    total = len(imgs)
    reviewed = 0
    total_boxes = 0
    for img in imgs:
        lp = label_path(img)
        if lp.exists():
            reviewed += 1
            text = lp.read_text(encoding="utf-8")
            boxes = parse_label_text(text)
            total_boxes += len(boxes)
    return (reviewed, total, total_boxes)
