"""Tests dataset-stats/prepare."""
from pathlib import Path
import cv2
import numpy as np
import pytest

from cs2bot.dataset.stats import scan_dataset, dataset_stats
from cs2bot.dataset.prepare import prepare_dataset

def make_fake_session(dir_path: Path, n=10, boxes_per_image=1):
    dir_path.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        img = np.random.randint(0,255,(480,640,3),dtype=np.uint8)
        cv2.imwrite(str(dir_path / f"frame_{i:06d}.jpg"), img)
        # label: si boxes_per_image>0 crear box ct
        txt = ""
        for _ in range(boxes_per_image):
            txt += "0 0.5 0.5 0.2 0.2\n"
        (dir_path / f"frame_{i:06d}.txt").write_text(txt, encoding="utf-8")

def test_scan_dataset_recursive(tmp_path):
    # crear src con subdirs
    s1 = tmp_path / "sess1"
    s2 = tmp_path / "sess2"
    make_fake_session(s1, n=5, boxes_per_image=1)
    make_fake_session(s2, n=3, boxes_per_image=0)  # vacías
    info = scan_dataset(tmp_path)
    assert info["total"] == 8
    assert info["reviewed_count"] == 8
    assert info["total_boxes"] == 5
    assert info["empty_images"] == 3

def test_dataset_warnings(tmp_path):
    s1 = tmp_path / "sess"
    make_fake_session(s1, n=10, boxes_per_image=1)  # 10 revisadas <100 debe avisar
    info = dataset_stats(tmp_path)
    assert any("<100" in w or "100" in w for w in info["warnings"])
    # <50 cajas por clase: tenemos 10 cajas ct, 0 t
    assert any("50" in w for w in info["warnings"])

def test_dataset_prepare_split_blocks(tmp_path):
    src = tmp_path / "src"
    # 2 sesiones, cada una 25 imagenes => con block_size 20 => sesión1: 2 bloques (20,5), sesión2: 2 bloques => total 4 bloques
    for sess_idx in range(2):
        sess = src / f"20240101_12000{sess_idx}"
        make_fake_session(sess, n=25, boxes_per_image=2)
    out = tmp_path / "out"
    result = prepare_dataset(src, out, val_fraction=0.2, block_size=20, seed=0, dry_run=False, force=False)
    assert result["created"] is True
    assert result["blocks"] == 4
    # val no vacío si >=2 bloques
    assert result["val"] > 0
    assert result["train"] > 0
    # dataset.yaml
    assert (out / "dataset.yaml").exists()
    import yaml
    y = yaml.safe_load((out / "dataset.yaml").read_text(encoding="utf-8"))
    assert y["train"] == "images/train"
    assert y["val"] == "images/val"
    assert y["nc"] == 2
    assert y["names"][0] == "ct"
    # no symlink, son copias
    assert (out / "images" / "train").exists()
    assert (out / "images" / "val").exists()
    # determinista: repetir con mismo seed da mismo split
    out2 = tmp_path / "out2"
    result2 = prepare_dataset(src, out2, val_fraction=0.2, block_size=20, seed=0, dry_run=False, force=False)
    assert result["train"] == result2["train"]
    assert result["val"] == result2["val"]
    # bloques no leakage: verificar que imágenes de mismo bloque están en mismo split
    # leer nombres train/val y comprobar que bloques completos no se parten
    # Simplificado: contar que cada split contiene bloques enteros
    assert result["train_blocks"] + result["val_blocks"] == 4

def test_dataset_prepare_dryrun_no_write(tmp_path):
    src = tmp_path / "src2"
    make_fake_session(src / "sess", n=5, boxes_per_image=1)
    out = tmp_path / "out_dry"
    result = prepare_dataset(src, out, val_fraction=0.2, block_size=2, seed=1, dry_run=True, force=False)
    assert result["created"] is False
    assert not out.exists() or not any(out.iterdir())

def test_dataset_prepare_reject_validation(tmp_path):
    src = tmp_path / "src_bad"
    sess = src / "sess"
    sess.mkdir(parents=True, exist_ok=True)
    img = np.zeros((10,10,3), dtype=np.uint8)
    cv2.imwrite(str(sess / "a.jpg"), img)
    (sess / "a.txt").write_text("0 1.5 0.5 0.2 0.2\n", encoding="utf-8")  # fuera 0..1
    out = tmp_path / "out_bad"
    result = prepare_dataset(src, out, dry_run=False)
    assert result.get("errors")
    assert not out.exists() or not any(out.iterdir())

def test_dataset_prepare_reject_out_not_empty(tmp_path):
    src = tmp_path / "src3"
    make_fake_session(src / "sess", n=5, boxes_per_image=1)
    out = tmp_path / "out3"
    out.mkdir(parents=True, exist_ok=True)
    (out / "existing.txt").write_text("hola", encoding="utf-8")
    with pytest.raises(FileExistsError):
        prepare_dataset(src, out, val_fraction=0.2, block_size=5, seed=0, dry_run=False, force=False)
    # con force sobre carpeta sin dataset.yaml debe rechazar
    with pytest.raises(FileExistsError, match="dataset.yaml"):
        prepare_dataset(src, out, val_fraction=0.2, block_size=5, seed=0, dry_run=False, force=True)
    # con force sí pero con dataset.yaml previo
    out2 = tmp_path / "out3b"
    result_ok = prepare_dataset(src, out2, val_fraction=0.2, block_size=5, seed=0, dry_run=False, force=False)
    assert result_ok["created"] is True
    (out2 / "images" / "train" / "viejo.jpg").write_text("viejo", encoding="utf-8")
    assert (out2 / "images" / "train" / "viejo.jpg").exists()
    result2 = prepare_dataset(src, out2, val_fraction=0.2, block_size=5, seed=0, dry_run=False, force=True)
    assert result2["created"] is True
    assert not (out2 / "images" / "train" / "viejo.jpg").exists()
    assert (out2 / "dataset.yaml").exists()

def test_dataset_prepare_val_not_empty_when_ge2_blocks(tmp_path):
    src = tmp_path / "src4"
    make_fake_session(src / "sess", n=40, boxes_per_image=1)
    out = tmp_path / "out4"
    # block_size 20 => 2 bloques, val_fraction 0.2 => int(0.4)=0 pero debe forzar 1
    result = prepare_dataset(src, out, val_fraction=0.2, block_size=20, seed=0, dry_run=False, force=False)
    assert result["val_blocks"] >= 1
    assert result["train_blocks"] >= 1

def test_dataset_prepare_assert_not_steamapps(tmp_path):
    src = tmp_path / "src5"
    make_fake_session(src / "sess", n=5, boxes_per_image=1)
    out = tmp_path / "steamapps" / "out"
    with pytest.raises(ValueError, match="steamapps"):
        prepare_dataset(src, out, dry_run=False)
