"""Tests LabelSession y store."""
from pathlib import Path
import tempfile
import cv2
import numpy as np

from cs2bot.labeling.session import LabelSession
from cs2bot.labeling.store import list_images, label_path, is_reviewed, load_boxes, save_boxes, progress
from cs2bot.labeling.yolo_format import Box

def test_session_small_discarded():
    sess = LabelSession(img_w=640, img_h=480, min_size_px=8)
    # caja muy chica <8px
    added = sess.add_box(10, 10, 12, 12)
    assert added is False
    assert len(sess.boxes) == 0
    # caja grande sí
    added = sess.add_box(10, 10, 50, 50)
    assert added is True
    assert len(sess.boxes) == 1

def test_session_undo_clear():
    sess = LabelSession(img_w=640, img_h=480)
    sess.add_box(10, 10, 100, 100)
    sess.add_box(20, 20, 120, 120)
    assert len(sess.boxes) == 2
    assert sess.undo() is True
    assert len(sess.boxes) == 1
    sess.clear()
    assert len(sess.boxes) == 0
    assert sess.undo() is False

def test_session_set_class():
    sess = LabelSession(img_w=640, img_h=480)
    sess.set_class(1)
    sess.add_box(0, 0, 100, 100)
    assert sess.boxes[0].cls == 1
    # cambiar y agregar otra
    sess.set_class(0)
    sess.add_box(0, 0, 100, 100)
    assert sess.boxes[1].cls == 0

def test_session_add_box_inverted_and_zero():
    sess = LabelSession(img_w=640, img_h=480, min_size_px=8)
    # invertida pero grande debe agregarse
    assert sess.add_box(100, 100, 10, 10) is True
    # w/h 0 en pixeles normalizadas -> box w/h 0 -> descartada
    # si coordenadas iguales, w=0 h=0 -> diff 0 < min_size ya descarta
    assert sess.add_box(10, 10, 10, 10) is False

def test_store_empty_and_reviewed(tmp_path):
    # directorio vacío
    assert list_images(tmp_path) == []
    # crear imagen
    img = np.zeros((10,10,3), dtype=np.uint8)
    p = tmp_path / "frame_000001.jpg"
    cv2.imwrite(str(p), img)
    assert len(list_images(tmp_path)) == 1
    # no revisada
    assert is_reviewed(p) is False
    assert load_boxes(p) == []
    # crear txt vacío -> revisada vacía (negativa)
    lp = label_path(p)
    lp.write_text("", encoding="utf-8")
    assert is_reviewed(p) is True
    assert load_boxes(p) == []
    # guardar cajas
    save_boxes(p, [Box(0,0.5,0.5,0.2,0.2)])
    assert lp.exists()
    boxes = load_boxes(p)
    assert len(boxes) == 1
    # progress
    rev, total, nboxes = progress(tmp_path)
    assert total == 1
    assert rev == 1
    assert nboxes == 1
    # atómica: contenido existe
    assert lp.read_text(encoding="utf-8").strip().startswith("0 ")

def test_store_list_sorted_non_recursive(tmp_path):
    # crear dos imágenes y una en subdir (no debe listarse si list_images no recursivo)
    img = np.zeros((5,5,3), dtype=np.uint8)
    cv2.imwrite(str(tmp_path / "b.jpg"), img)
    cv2.imwrite(str(tmp_path / "a.jpg"), img)
    sub = tmp_path / "sub"
    sub.mkdir()
    cv2.imwrite(str(sub / "c.jpg"), img)
    lst = list_images(tmp_path)
    names = [p.name for p in lst]
    assert names == ["a.jpg", "b.jpg"]

def test_progress_counts(tmp_path):
    img = np.zeros((5,5,3), dtype=np.uint8)
    for i in range(3):
        cv2.imwrite(str(tmp_path / f"frame_{i:06d}.jpg"), img)
    # revisada 2 con cajas
    save_boxes(tmp_path / "frame_000000.jpg", [Box(0,0.5,0.5,0.1,0.1), Box(1,0.3,0.3,0.1,0.1)])
    save_boxes(tmp_path / "frame_000001.jpg", [])
    # 000002 sin revisar
    rev, total, total_cajas = progress(tmp_path)
    assert total == 3
    assert rev == 2
    assert total_cajas == 2
