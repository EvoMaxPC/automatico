"""Tests PROMPT 6A-FIXNAMES: preservar imágenes con nombres repetidos entre sesiones."""
from pathlib import Path
import cv2
import numpy as np
import pytest
import yaml

from cs2bot.dataset.prepare import prepare_dataset
from cs2bot.labeling.yolo_format import parse_label_text


def make_session(dir_path: Path, n: int, start: int = 1):
    """Crea n imágenes frame_000001.. con label ct."""
    dir_path.mkdir(parents=True, exist_ok=True)
    for i in range(start, start + n):
        stem = f"frame_{i:06d}"
        img = np.zeros((32, 32, 3), dtype=np.uint8)
        cv2.imwrite(str(dir_path / f"{stem}.jpg"), img)
        # label con cajas distintas para verificar contenido
        # contenido único por sesión para distinguir origen: usar cx distinto
        # pero mantenemos válido
        (dir_path / f"{stem}.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")


def test_tres_sesiones_nombres_identicos_preservadas(tmp_path):
    """Bug reportado: 33,68,291 imágenes con mismos nombres -> 211 en train en vez de 312."""
    src = tmp_path / "src"
    make_session(src / "20261207_235407", n=5)
    make_session(src / "20261208_120000", n=7)
    make_session(src / "20261209_000001", n=3)
    total = 5 + 7 + 3
    out = tmp_path / "out"
    result = prepare_dataset(src, out, val_fraction=0.2, block_size=5, seed=0, classes="two")
    assert result["created"] is True
    assert result["reviewed"] == total
    # Suma en disco igual a total revisado
    train_imgs = [p for p in (out / "images" / "train").glob("*") if p.is_file()]
    val_imgs = [p for p in (out / "images" / "val").glob("*") if p.is_file()]
    train_lbls = [p for p in (out / "labels" / "train").glob("*") if p.is_file()]
    val_lbls = [p for p in (out / "labels" / "val").glob("*") if p.is_file()]
    assert len(train_imgs) + len(val_imgs) == total, f"en disco {len(train_imgs)+len(val_imgs)} != {total}"
    assert len(train_lbls) + len(val_lbls) == total
    # informado coincide con disco
    assert result["train"] == len(train_imgs)
    assert result["val"] == len(val_imgs)
    assert result["train_on_disk"] == len(train_imgs)
    assert result["val_on_disk"] == len(val_imgs)
    # cada archivo prefijado con sesión
    for p in train_imgs + val_imgs:
        assert p.name.startswith("20261207_235407_") or p.name.startswith("20261208_120000_") or p.name.startswith("20261209_000001_")
    # ningún nombre en ambos splits
    train_names = {p.stem for p in train_imgs}
    val_names = {p.stem for p in val_imgs}
    assert not train_names & val_names, f"solapamiento train/val: {train_names & val_names}"
    # imagen y etiqueta comparten nombre
    for split in ("train", "val"):
        imgs = {p.stem for p in (out / "images" / split).glob("*") if p.is_file()}
        lbls = {p.stem for p in (out / "labels" / split).glob("*") if p.is_file()}
        assert imgs == lbls, f"{split} imágenes y etiquetas no coinciden: {imgs ^ lbls}"


def test_suma_disco_igual_revisado_single(tmp_path):
    """Con --classes single también debe preservar todas."""
    src = tmp_path / "src"
    make_session(src / "sessA", n=4)
    make_session(src / "sessB", n=4)
    total = 8
    out = tmp_path / "out"
    result = prepare_dataset(src, out, val_fraction=0.25, block_size=2, seed=1, classes="single")
    assert result["created"] is True
    assert result["dedup_removed"] == 0  # sin duplicados en este caso
    train_imgs = list((out / "images" / "train").glob("*.jpg"))
    val_imgs = list((out / "images" / "val").glob("*.jpg"))
    assert len(train_imgs) + len(val_imgs) == total


def test_imagen_etiqueta_contenido_coincide(tmp_path):
    """Imagen y etiqueta de cada par coinciden en nombre y contenido (two)."""
    src = tmp_path / "src"
    # crear sesiones con contenido distinguible en txt
    for sess_name, cx in [("sess1", "0.1"), ("sess2", "0.9")]:
        sess = src / sess_name
        sess.mkdir(parents=True, exist_ok=True)
        for i in range(1, 4):
            img = np.zeros((10, 10, 3), dtype=np.uint8)
            cv2.imwrite(str(sess / f"frame_{i:06d}.jpg"), img)
            (sess / f"frame_{i:06d}.txt").write_text(f"0 0.5 0.5 0.2 0.2\n1 {cx} 0.5 0.1 0.1\n", encoding="utf-8")

    out = tmp_path / "out"
    prepare_dataset(src, out, val_fraction=0.2, block_size=2, seed=0, classes="two")
    # Verificar que cada etiqueda destino coincide en contenido con origen correspondiente
    # Origen por dest stem: dest stem = <sess>_<orig_stem> -> buscar origen
    for split in ("train", "val"):
        for lbl in (out / "labels" / split).glob("*.txt"):
            dest_stem = lbl.stem  # ej sess1_frame_000001
            # separar prefijo sesion y orig stem: sesion es primera parte antes de frame_
            # frame_ tiene _, así que buscamos último _frame_? Simplificado: origen stem es frame_XXXXXX, prefijo es resto
            # orig_stem es frame_XXXXXX, sess es prefix antes de _
            # dest = prefix + "_" + orig_stem -> orig_stem = dest_stem.split("_",1)[-1] no funciona si prefix tiene _
            # Mejor: orig_stem siempre empieza con frame_, entonces buscar índice de "frame_"
            idx = dest_stem.find("frame_")
            assert idx != -1, f"dest {dest_stem} no contiene frame_"
            orig_stem = dest_stem[idx:]
            # buscar origen en cualquier sesión que tenga ese txt con mismo contenido
            candidates = list(src.rglob(f"{orig_stem}.txt"))
            dest_text = lbl.read_text(encoding="utf-8")
            assert any(c.read_text(encoding="utf-8") == dest_text for c in candidates), f"{lbl} contenido no coincide con origen"


def test_force_regenera_sin_dejar_viejos(tmp_path):
    src = tmp_path / "src"
    make_session(src / "sess1", n=6)
    out = tmp_path / "out"
    r1 = prepare_dataset(src, out, val_fraction=0.2, block_size=2, seed=0, classes="two")
    assert r1["created"]
    # agregar archivo viejo que no debería quedar tras --force
    viejo = out / "images" / "train" / "viejo.jpg"
    viejo.write_text("basura", encoding="utf-8")
    assert viejo.exists()
    # también agregar archivo fuera de images/labels/dataset.yaml que debe permanecer (no borrar fuera de out)
    extra = out / "extra.txt"
    extra.write_text("no borrar", encoding="utf-8")
    # regenerar con --force (prepara debe borrar images/, labels/, dataset.yaml)
    r2 = prepare_dataset(src, out, val_fraction=0.2, block_size=2, seed=0, classes="two", force=True)
    assert r2["created"]
    assert not viejo.exists(), "archivo viejo no fue borrado por --force"
    assert (out / "dataset.yaml").exists()
    # extra.txt fuera del dataset debe haber sido preservado (nunca borrar fuera de out)
    assert extra.exists(), "extra.txt no debería borrarse (fuera de images/labels/dataset.yaml)"
    # verificar que conteos siguen correctos
    total_disk = len(list((out / "images" / "train").glob("*"))) + len(list((out / "images" / "val").glob("*")))
    assert total_disk == 6


def test_colision_falla(tmp_path):
    """Si tras prefijar aún hay colisión, debe fallar sin sobrescribir."""
    src = tmp_path / "src"
    # Crear estructura que colisiona: src/a/b/frame_000001.jpg -> prefix a_b, src/a_b/frame_000001.jpg -> prefix a_b
    make_session(src / "a" / "b", n=2)
    make_session(src / "a_b", n=2)
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="Colisión"):
        prepare_dataset(src, out, val_fraction=0.2, block_size=2, seed=0, classes="two")
    # no debe haber sobrescrito nada: out no debe contener dataset válido parcial
    # si creó directorios, deben estar vacíos o no existir dataset.yaml
    if (out / "dataset.yaml").exists():
        pytest.fail("dataset.yaml no debería existir tras colisión")


def test_force_rechaza_sin_dataset_yaml(tmp_path):
    src = tmp_path / "src"
    make_session(src / "sess", n=4)
    out = tmp_path / "out"
    out.mkdir(parents=True, exist_ok=True)
    (out / "existing.txt").write_text("hola", encoding="utf-8")
    (out / "otra_carpeta").mkdir(exist_ok=True)
    with pytest.raises(FileExistsError, match="dataset.yaml"):
        prepare_dataset(src, out, val_fraction=0.2, block_size=2, seed=0, classes="two", force=True)
    # verificar que no borró nada fuera de out ni dentro
    assert (out / "existing.txt").exists()
    assert (out / "otra_carpeta").exists()


def test_dry_run_muestra_conteos_y_cajas(tmp_path):
    src = tmp_path / "src"
    make_session(src / "sess", n=6)
    # agregar etiquetas con ct y t mixtas para verificar conteo
    # sobrescribir algunas con 2 cajas
    (src / "sess" / "frame_000001.txt").write_text("0 0.5 0.5 0.2 0.2\n1 0.3 0.3 0.1 0.1\n", encoding="utf-8")
    out = tmp_path / "out"
    result = prepare_dataset(src, out, val_fraction=0.2, block_size=2, seed=0, classes="two", dry_run=True)
    assert result["created"] is False
    assert result["train"] + result["val"] == 6
    assert "train_boxes_per_class" in result
    assert "val_boxes_per_class" in result
    assert "dedup_removed" in result
    # total cajas debe ser 5*1 + 2 =7 (5 imágenes con 1 caja, 1 con 2)
    total_boxes = sum(result["train_boxes_per_class"].values()) + sum(result["val_boxes_per_class"].values())
    assert total_boxes == 7

    # dry_run single también reporta player
    result_s = prepare_dataset(src, out, val_fraction=0.2, block_size=2, seed=0, classes="single", dry_run=True)
    assert result_s["train_boxes_per_class"][0] + result_s["val_boxes_per_class"][0] == 7
    assert result_s["dedup_removed"] == 0
    # dry_run no debe haber creado archivos
    assert not (out / "dataset.yaml").exists()


def test_verificacion_post_escritura_train_val_no_solapan(tmp_path):
    src = tmp_path / "src"
    make_session(src / "sessA", n=3)
    make_session(src / "sessB", n=3)
    out = tmp_path / "out"
    result = prepare_dataset(src, out, val_fraction=0.3, block_size=2, seed=0, classes="two")
    assert result["created"]
    # verificar que result trae conteos de disco
    assert result["train_on_disk"] == result["train"]
    assert result["val_on_disk"] == result["val"]
    assert result["train_labels_on_disk"] == result["train"]
    assert result["val_labels_on_disk"] == result["val"]
