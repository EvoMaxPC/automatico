"""Tests training.py build_train_args y preflight."""
from pathlib import Path
import cv2
import numpy as np
import yaml

from cs2bot.vision.training import build_train_args, preflight_dataset
from cs2bot.dataset.prepare import prepare_dataset
from cs2bot.vision.classes import CLASS_NAMES


def test_build_train_args_exact():
    args = build_train_args(
        data_yaml="data/dataset/dataset.yaml",
        model="yolov8n.pt",
        epochs=50,
        imgsz=640,
        batch=16,
        device="auto",
        project="runs/detect",
        name="cs2bot",
        patience=20,
    )
    # debe contener solo claves permitidas
    allowed = {"data", "epochs", "imgsz", "batch", "device", "project", "name", "patience", "seed", "workers"}
    assert set(args.keys()).issubset(allowed)
    assert args["data"] == "data/dataset/dataset.yaml"
    assert args["epochs"] == 50
    assert args["imgsz"] == 640
    assert args["batch"] == 16
    assert args["device"] == "auto"
    assert args["project"] == "runs/detect"
    assert args["name"] == "cs2bot"
    assert args["patience"] == 20
    # sin claves extra
    assert "model" not in args  # model se pasa a YOLO(), no a train


def test_preflight_valid(tmp_path):
    # crear dataset válido via prepare_dataset
    src = tmp_path / "src"
    # 2 sesiones para tener suficientes imágenes
    for sess_idx in range(2):
        sess = src / f"20240101_12000{sess_idx}"
        sess.mkdir(parents=True, exist_ok=True)
        for i in range(60):
            img = np.zeros((640, 640, 3), dtype=np.uint8)
            cv2.imwrite(str(sess / f"frame_{i:06d}.jpg"), img)
            (sess / f"frame_{i:06d}.txt").write_text("0 0.5 0.5 0.2 0.2\n" if i % 2 == 0 else "1 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    out = tmp_path / "out"
    res = prepare_dataset(src, out, val_fraction=0.2, block_size=20, seed=0)
    assert res["created"]
    yaml_path = out / "dataset.yaml"
    msgs = preflight_dataset(yaml_path)
    # no debe haber errores
    errors = [m for m in msgs if m.startswith("error:")]
    assert errors == [], msgs
    # puede haber avisos si <100? pero tenemos 120 imágenes, entonces no
    # train tiene 80? depende split: 120 revisadas, block_size20 => 6 bloques, val 1 bloque => train 100, val 20 -> no warnings
    # verificar que preflight no da error


def test_preflight_missing_yaml(tmp_path):
    msgs = preflight_dataset(tmp_path / "nope.yaml")
    assert any("no existe" in m for m in msgs)


def test_preflight_missing_keys(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("path: /tmp\n", encoding="utf-8")
    msgs = preflight_dataset(p)
    assert any("falta clave" in m for m in msgs)


def test_preflight_missing_folder(tmp_path):
    p = tmp_path / "ds.yaml"
    p.write_text(yaml.safe_dump({"path": str(tmp_path), "train": "images/train", "val": "images/val", "names": {0: "ct", 1: "t"}}), encoding="utf-8")
    msgs = preflight_dataset(p)
    assert any("no existe carpeta" in m for m in msgs)


def test_preflight_image_without_label(tmp_path):
    src = tmp_path / "src2"
    sess = src / "sess"
    sess.mkdir(parents=True, exist_ok=True)
    img = np.zeros((10, 10, 3), dtype=np.uint8)
    cv2.imwrite(str(sess / "a.jpg"), img)
    (sess / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    # crear dataset manualmente sin usar prepare para tener caso de imagen sin label
    # Haremos dataset out con imagen sin label
    out = tmp_path / "out2"
    (out / "images" / "train").mkdir(parents=True, exist_ok=True)
    (out / "images" / "val").mkdir(parents=True, exist_ok=True)
    (out / "labels" / "train").mkdir(parents=True, exist_ok=True)
    (out / "labels" / "val").mkdir(parents=True, exist_ok=True)
    # copiar imagen sin label a train
    cv2.imwrite(str(out / "images" / "train" / "a.jpg"), img)
    # no crear label
    # crear val con una imagen válida
    cv2.imwrite(str(out / "images" / "val" / "b.jpg"), img)
    (out / "labels" / "val" / "b.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    yaml_path = out / "dataset.yaml"
    yaml_path.write_text(yaml.safe_dump({"path": str(out), "train": "images/train", "val": "images/val", "names": {0: "ct", 1: "t"}, "nc": 2}), encoding="utf-8")
    msgs = preflight_dataset(yaml_path)
    assert any("no tiene label" in m for m in msgs)


def test_preflight_names_distinct(tmp_path):
    src = tmp_path / "src3"
    sess = src / "sess"
    sess.mkdir(parents=True, exist_ok=True)
    for i in range(2):
        img = np.zeros((10, 10, 3), dtype=np.uint8)
        cv2.imwrite(str(sess / f"f{i}.jpg"), img)
        (sess / f"f{i}.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    out = tmp_path / "out3"
    prepare_dataset(src, out, val_fraction=0.5, block_size=1, seed=0)
    # modificar yaml names
    yaml_path = out / "dataset.yaml"
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    data["names"] = {0: "ct", 1: "x"}
    yaml_path.write_text(yaml.safe_dump(data), encoding="utf-8")
    msgs = preflight_dataset(yaml_path)
    assert any("no coincide" in m for m in msgs)


def test_preflight_warnings_pocas_imagenes(tmp_path):
    src = tmp_path / "src4"
    sess = src / "sess"
    sess.mkdir(parents=True, exist_ok=True)
    for i in range(10):
        img = np.zeros((10, 10, 3), dtype=np.uint8)
        cv2.imwrite(str(sess / f"f{i}.jpg"), img)
        (sess / f"f{i}.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    out = tmp_path / "out4"
    prepare_dataset(src, out, val_fraction=0.2, block_size=5, seed=0)
    yaml_path = out / "dataset.yaml"
    msgs = preflight_dataset(yaml_path)
    # debe avisar train <100 y val <20
    assert any("menos de 100" in m for m in msgs)
    assert any("menos de 20" in m for m in msgs)

