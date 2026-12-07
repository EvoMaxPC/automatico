"""Formato YOLO: Box y conversión píxeles <-> normalizado."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Box:
    """Caja YOLO normalizada."""

    cls: int
    cx: float
    cy: float
    w: float
    h: float


def box_from_pixels(
    cls: int, x1: float, y1: float, x2: float, y2: float, img_w: int, img_h: int
) -> Box:
    """Crea Box desde píxeles, ordenando esquinas y recortando al borde."""
    # Ordenar esquinas
    xa = min(x1, x2)
    xb = max(x1, x2)
    ya = min(y1, y2)
    yb = max(y1, y2)
    # Recortar al borde
    xa = max(0.0, min(xa, float(img_w)))
    xb = max(0.0, min(xb, float(img_w)))
    ya = max(0.0, min(ya, float(img_h)))
    yb = max(0.0, min(yb, float(img_h)))
    w = xb - xa
    h = yb - ya
    cx = xa + w / 2.0
    cy = ya + h / 2.0
    # Normalizar
    return Box(
        cls=int(cls),
        cx=cx / float(img_w) if img_w else 0.0,
        cy=cy / float(img_h) if img_h else 0.0,
        w=w / float(img_w) if img_w else 0.0,
        h=h / float(img_h) if img_h else 0.0,
    )


def box_to_pixels(box: Box, img_w: int, img_h: int) -> tuple[int, int, int, int]:
    """Convierte Box normalizado a píxeles (x1,y1,x2,y2) enteros."""
    w = box.w * float(img_w)
    h = box.h * float(img_h)
    cx = box.cx * float(img_w)
    cy = box.cy * float(img_h)
    x1 = int(round(cx - w / 2.0))
    y1 = int(round(cy - h / 2.0))
    x2 = int(round(cx + w / 2.0))
    y2 = int(round(cy + h / 2.0))
    # Recortar
    x1 = max(0, min(x1, img_w))
    x2 = max(0, min(x2, img_w))
    y1 = max(0, min(y1, img_h))
    y2 = max(0, min(y2, img_h))
    return (x1, y1, x2, y2)


def parse_label_text(text: str) -> list[Box]:
    """Parsea texto YOLO a lista de Box (ignora líneas vacías)."""
    boxes: list[Box] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            # Línea malformada: la ignoramos acá, validate se encarga
            continue
        try:
            cls = int(parts[0])
            cx, cy, w, h = map(float, parts[1:])
        except ValueError:
            continue
        boxes.append(Box(cls=cls, cx=cx, cy=cy, w=w, h=h))
    return boxes


def serialize_boxes(boxes: list[Box]) -> str:
    """Serializa cajas a texto YOLO con 6 decimales."""
    lines: list[str] = []
    for b in boxes:
        lines.append(f"{b.cls} {b.cx:.6f} {b.cy:.6f} {b.w:.6f} {b.h:.6f}")
    if not lines:
        return ""
    return "\n".join(lines) + "\n"


def validate_label_text(text: str, num_classes: int) -> list[str]:
    """Valida texto YOLO y devuelve lista de errores con número de línea."""
    errors: list[str] = []
    lines = text.splitlines()
    for idx, raw in enumerate(lines, start=1):
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            errors.append(f"{idx}: línea malformada (se esperaban 5 columnas)")
            continue
        # clase
        try:
            cls = int(parts[0])
        except ValueError:
            errors.append(f"{idx}: clase no es entero")
            continue
        if cls < 0 or cls >= num_classes:
            errors.append(f"{idx}: clase fuera de rango [0,{num_classes-1}]")
            continue
        # valores
        try:
            vals = list(map(float, parts[1:]))
        except ValueError:
            errors.append(f"{idx}: valores no son números")
            continue
        cx, cy, w, h = vals
        # rango 0..1
        if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 <= w <= 1.0 and 0.0 <= h <= 1.0):
            errors.append(f"{idx}: valores fuera de 0..1")
            continue
        if w <= 0 or h <= 0:
            errors.append(f"{idx}: w o h <= 0")
            continue
    return errors
