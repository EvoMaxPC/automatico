"""Sesión de etiquetado para una imagen."""

from __future__ import annotations

from dataclasses import dataclass, field

from cs2bot.labeling.yolo_format import Box, box_from_pixels, serialize_boxes


@dataclass
class LabelSession:
    """Estado mutable de una imagen."""

    img_w: int
    img_h: int
    boxes: list[Box] = field(default_factory=list)
    current_class: int = 0
    min_size_px: int = 8

    def set_class(self, cls: int) -> None:
        """Cambia clase actual."""
        self.current_class = int(cls)

    def add_box(self, x1: float, y1: float, x2: float, y2: float) -> bool:
        """Agrega caja desde píxeles. Descarta si < min_size_px. Devuelve si se agregó."""
        w = abs(x2 - x1)
        h = abs(y2 - y1)
        if w < self.min_size_px or h < self.min_size_px:
            return False
        box = box_from_pixels(self.current_class, x1, y1, x2, y2, self.img_w, self.img_h)
        # Validar que w/h normalizados >0 (si recorte deja 0, descartar)
        if box.w <= 0 or box.h <= 0:
            return False
        self.boxes.append(box)
        return True

    def undo(self) -> bool:
        """Deshace última caja. Devuelve si había algo."""
        if not self.boxes:
            return False
        self.boxes.pop()
        return True

    def clear(self) -> None:
        """Borra todas las cajas."""
        self.boxes.clear()

    def to_text(self) -> str:
        """Serializa a texto YOLO."""
        return serialize_boxes(self.boxes)

    def load_text(self, text: str) -> None:
        """Carga desde texto YOLO."""
        from cs2bot.labeling.yolo_format import parse_label_text

        self.boxes = parse_label_text(text)
