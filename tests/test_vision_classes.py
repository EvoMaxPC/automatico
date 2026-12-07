"""Tests visión clases."""
from cs2bot.vision.classes import CLASS_NAMES, CLASS_TO_ID, ID_TO_CLASS

def test_class_names():
    assert CLASS_NAMES == ("ct", "t")
    assert len(CLASS_NAMES) == 2

def test_class_to_id():
    assert CLASS_TO_ID["ct"] == 0
    assert CLASS_TO_ID["t"] == 1

def test_id_to_class():
    assert ID_TO_CLASS[0] == "ct"
    assert ID_TO_CLASS[1] == "t"
