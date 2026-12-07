"""Tests YOLO format."""
from cs2bot.labeling.yolo_format import Box, box_from_pixels, box_to_pixels, parse_label_text, serialize_boxes, validate_label_text

def test_round_trip():
    # Box normalizado -> pixeles -> Box should be close
    img_w, img_h = 640, 480
    b = Box(cls=0, cx=0.5, cy=0.5, w=0.2, h=0.3)
    x1, y1, x2, y2 = box_to_pixels(b, img_w, img_h)
    b2 = box_from_pixels(b.cls, x1, y1, x2, y2, img_w, img_h)
    assert b.cls == b2.cls
    assert abs(b.cx - b2.cx) < 0.01
    assert abs(b.cy - b2.cy) < 0.01
    assert abs(b.w - b2.w) < 0.01
    assert abs(b.h - b2.h) < 0.01

def test_inverted_corners():
    img_w, img_h = 640, 480
    a = box_from_pixels(0, 10, 10, 100, 100, img_w, img_h)
    b = box_from_pixels(0, 100, 100, 10, 10, img_w, img_h)
    assert a == b

def test_crop_to_border():
    img_w, img_h = 640, 480
    # fuera de borde negativo y grande
    b = box_from_pixels(0, -50, -20, 1000, 1000, img_w, img_h)
    x1, y1, x2, y2 = box_to_pixels(b, img_w, img_h)
    assert 0 <= x1 <= img_w
    assert 0 <= x2 <= img_w
    assert 0 <= y1 <= img_h
    assert 0 <= y2 <= img_h
    # normalizado dentro 0..1
    assert 0 <= b.cx <= 1
    assert 0 <= b.w <= 1

def test_parse_ignore_empty():
    text = "0 0.5 0.5 0.2 0.2\n\n1 0.1 0.1 0.1 0.1\n"
    boxes = parse_label_text(text)
    assert len(boxes) == 2

def test_serialize_6_decimals():
    b = Box(cls=1, cx=0.5, cy=0.25, w=0.1, h=0.2)
    txt = serialize_boxes([b])
    # debe tener 6 decimales
    assert "0.500000" in txt
    assert "0.250000" in txt
    # línea termina con newline
    assert txt.endswith("\n")
    # round-trip parse
    assert parse_label_text(txt)[0] == b

def test_validate_malformed():
    errs = validate_label_text("0 0.5 0.5\n", 2)
    assert any("1:" in e and "5 columnas" in e for e in errs)

def test_validate_class_not_int():
    errs = validate_label_text("x 0.5 0.5 0.2 0.2\n", 2)
    assert any("1:" in e and "clase" in e.lower() for e in errs)

def test_validate_class_out_of_range():
    errs = validate_label_text("2 0.5 0.5 0.2 0.2\n", 2)
    assert any("fuera de rango" in e for e in errs)

def test_validate_non_numeric():
    errs = validate_label_text("0 a b c d\n", 2)
    assert any("no son números" in e or "valores" in e for e in errs)

def test_validate_out_of_01():
    errs = validate_label_text("0 1.5 0.5 0.2 0.2\n", 2)
    assert any("0..1" in e for e in errs)

def test_validate_wh_zero():
    errs = validate_label_text("0 0.5 0.5 0.0 0.2\n", 2)
    assert any("w o h" in e for e in errs)

def test_validate_line_numbers():
    txt = "0 0.5 0.5 0.2 0.2\nbad line\n1 0.5 0.5 0 0\n"
    errs = validate_label_text(txt, 2)
    # línea 2 malformada, línea 3 w/h 0
    assert any(e.startswith("2:") for e in errs)
    assert any(e.startswith("3:") for e in errs)
