"""GUI de etiquetado con OpenCV (delgada, lazy import)."""

from __future__ import annotations

from pathlib import Path

import cv2  # type: ignore[import-untyped]
import numpy as np

from cs2bot.labeling.session import LabelSession
from cs2bot.labeling.store import label_path, list_images, load_boxes, save_boxes
from cs2bot.labeling.yolo_format import box_to_pixels
from cs2bot.vision.classes import CLASS_NAMES

# Colores BGR por clase: ct azul, t naranja
COLORS = {
    0: (255, 0, 0),  # ct azul (BGR)
    1: (0, 128, 255),  # t naranja
}


def _draw_boxes(img: np.ndarray, session: LabelSession) -> np.ndarray:
    """Dibuja cajas sobre copia de img."""
    out = img.copy()
    for box in session.boxes:
        x1, y1, x2, y2 = box_to_pixels(box, session.img_w, session.img_h)
        color = COLORS.get(box.cls, (0, 255, 0))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = CLASS_NAMES[box.cls] if 0 <= box.cls < len(CLASS_NAMES) else str(box.cls)
        cv2.putText(out, label, (x1, max(10, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    return out


def normalize_key(code: int) -> str:
    """Normaliza códigos de cv2.waitKeyEx a nombre de tecla.

    Mapea flechas de Windows (2424832 izq, 2555904 der, 2490368 arriba, 2621440 abajo)
    y de Linux/GTK (65361 izq/81, 65363 der/83), Enter (13 y 10), Esc (27),
    espacio (32) y letras/dígitos a minúsculas.
    """
    if code is None or code == -1:
        return ""
    # Flechas Windows waitKeyEx
    if code == 2424832:
        return "left"
    if code == 2555904:
        return "right"
    if code == 2490368:
        return "up"
    if code == 2621440:
        return "down"
    # Flechas Linux/GTK
    if code == 65361:
        return "left"
    if code == 65363:
        return "right"
    # Flechas con &0xFF (81 izq, 83 der)
    if code == 81:
        return "left"
    if code == 83:
        return "right"
    # Enter, Esc, espacio
    if code in (13, 10):
        return "enter"
    if code == 27:
        return "esc"
    if code == 32:
        return "space"
    # Letras/dígitos (cv2 devuelve ord)
    if 32 <= code <= 126:
        try:
            ch = chr(code)
            if ch.isprintable():
                return ch.lower()
        except Exception:
            pass
    # También manejar mayúsculas por si llegan sin lower
    # Ya está en lower arriba
    return ""


def _has_display() -> bool:
    """Intenta detectar si hay display disponible."""
    # Intentar crear una ventana dummy y destruirla
    try:
        # En headless, esto puede lanzar excepción o retornar -1
        # Probamos con namedWindow
        cv2.namedWindow("test", cv2.WINDOW_NORMAL)
        cv2.destroyWindow("test")
        return True
    except Exception:
        return False
    # También chequear DISPLAY en Linux
    import os

    if os.name == "posix" and "DISPLAY" not in os.environ and "WAYLAND_DISPLAY" not in os.environ:
        return False
    return True


def run_label_gui(
    directory: Path,
    only_unreviewed: bool = True,
    min_size: int = 8,
    start: int | None = None,
    review: bool = False,
) -> None:
    """Ejecuta GUI de etiquetado. Lanza RuntimeError si no hay display."""
    # Lazy check de display
    try:
        # Intentar importar highgui
        import cv2 as cv2_local  # noqa: F401
    except Exception as exc:
        raise RuntimeError(f"no hay interfaz gráfica disponible: {exc}") from exc

    # Verificar display
    import os

    if os.name != "nt":
        # En Linux, si no hay DISPLAY ni WAYLAND, fallar rápido
        if "DISPLAY" not in os.environ and "WAYLAND_DISPLAY" not in os.environ:
            raise RuntimeError("no hay interfaz gráfica disponible (sin DISPLAY)")

    images = list_images(directory)
    if not images:
        print(f"No hay imágenes en {directory}")
        return

    # Filtrar según --review y --only-unreviewed (por defecto solo no revisadas)
    # --review incluye también los ya etiquetados; si review=True ignoramos only_unreviewed
    if not review and only_unreviewed:
        filtered = [p for p in images if not label_path(p).exists()]
        if not filtered:
            print("Todas las imágenes ya están revisadas.")
            return
        images = filtered

    # Validar --start (1-indexado)
    if start is not None:
        if not 1 <= start <= len(images):
            raise ValueError(f"--start debe estar entre 1 y {len(images)} (recibido {start})")
        idx = start - 1
    else:
        idx = 0
    # Cache de sesiones por índice
    sessions: dict[int, LabelSession] = {}

    # Variables para dibujo con mouse
    drawing = False
    start_pt = None
    current_pt = None

    def mouse_callback(event, x, y, flags, param):  # type: ignore[no-untyped-def]
        nonlocal drawing, start_pt, current_pt
        if event == cv2.EVENT_LBUTTONDOWN:
            drawing = True
            start_pt = (x, y)
            current_pt = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and drawing:
            current_pt = (x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            drawing = False
            if start_pt is not None:
                x1, y1 = start_pt
                x2, y2 = x, y
                sess = sessions.get(idx)
                if sess is not None:
                    sess.add_box(x1, y1, x2, y2)
            start_pt = None
            current_pt = None

    window_name = "cs2bot label - b/<-:anterior n/espacio:guardar+siguiente q/Esc:salir 1/2:clase u:deshacer c:limpiar"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    cv2.setMouseCallback(window_name, mouse_callback)

    def load_session(i: int) -> LabelSession:
        if i in sessions:
            return sessions[i]
        img_path = images[i]
        # Cargar imagen para tamaño
        img = cv2.imread(str(img_path))
        if img is None:
            h, w = 720, 1280
        else:
            h, w = img.shape[:2]
        sess = LabelSession(img_w=w, img_h=h, min_size_px=min_size)
        # Cargar cajas existentes si .txt existe (para poder editar al volver)
        boxes = load_boxes(img_path)
        sess.boxes = boxes
        sessions[i] = sess
        return sess

    def save_current():
        sess = sessions.get(idx)
        if sess is None:
            return
        img_path = images[idx]
        save_boxes(img_path, sess.boxes)

    # Cargar primera (respetando --start)
    sess = load_session(idx)

    while True:
        img_path = images[idx]
        # Recargar imagen cada vez (por si cambió)
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"No se pudo leer {img_path}")
            idx = (idx + 1) % len(images)
            continue

        # Actualizar sesión con tamaño actual (por si imagen tiene otro tamaño)
        h, w = img.shape[:2]
        sess = load_session(idx)
        sess.img_w = w
        sess.img_h = h

        # Dibujar
        display = _draw_boxes(img, sess)
        # Overlay info
        info = f"{img_path.name}  {idx+1}/{len(images)}  clase:{CLASS_NAMES[sess.current_class]} ({sess.current_class})  cajas:{len(sess.boxes)}"
        help_text = "1:ct 2:t u:deshacer c:limpiar b/<-:anterior n/espacio:guardar+siguiente q/Esc:salir"
        # Fondo semitransparente oscuro detrás del texto de ayuda para no pisar HUD
        overlay = display.copy()
        # Barra inferior para ayuda (30px alto)
        cv2.rectangle(overlay, (0, h - 25), (w, h), (0, 0, 0), -1)
        # Barra superior para info (25px alto)
        cv2.rectangle(overlay, (0, 0), (w, 25), (0, 0, 0), -1)
        alpha = 0.5
        cv2.addWeighted(overlay, alpha, display, 1 - alpha, 0, display)
        cv2.putText(display, info, (10, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(display, help_text, (10, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        # Si se está dibujando, mostrar rectángulo temporal
        if drawing and start_pt and current_pt:
            cv2.rectangle(display, start_pt, current_pt, (0, 255, 0), 1)

        cv2.imshow(window_name, display)
        code = cv2.waitKeyEx(30)
        if code == -1:
            continue
        key = normalize_key(code)
        if not key:
            continue
        # q o Esc
        if key in ("q", "esc"):
            save_current()
            break
        elif key == "1":
            sess.set_class(0)
        elif key == "2":
            sess.set_class(1)
        elif key == "u":
            sess.undo()
        elif key == "c":
            sess.clear()
        elif key in ("space", "enter", "right", "n"):
            save_current()
            if idx + 1 < len(images):
                idx += 1
            else:
                print("Última imagen, guardando y saliendo.")
                break
        elif key in ("left", "b"):
            # Guardar primero el frame actual para no perder cajas
            save_current()
            if idx > 0:
                idx -= 1

    cv2.destroyAllWindows()
