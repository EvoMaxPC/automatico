"""Tests opcion single class dataset-prepare (PROMPT 6A-SINGLE)."""
from pathlib import Path
import cv2
import numpy as np
import yaml

from cs2bot.dataset.prepare import prepare_dataset
from cs2bot.dataset.stats import dataset_stats
from cs2bot.labeling.yolo_format import parse_label_text

def _make_session_with_mixed_classes(dir_path: Path, n=6):
    """Crea n imagenes con labels mixtos ct(0) y t(1)."""
    dir_path.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        img = np.zeros((64, 64, 3), dtype=np.uint8)
        cv2.imwrite(str(dir_path / f"frame_{i:06d}.jpg"), img)
        # Alternar: par ct, impar t, y cada tercera con ambas
        if i % 3 == 2:
            txt = "0 0.5 0.5 0.2 0.2\n1 0.3 0.3 0.1 0.1\n"
        elif i % 2 == 0:
            txt = "0 0.5 0.5 0.2 0.2\n"
        else:
            txt = "1 0.5 0.5 0.2 0.2\n"
        (dir_path / f"frame_{i:06d}.txt").write_text(txt, encoding="utf-8")

def _read_out_labels(out: Path):
    labels = []
    for p in (out / "labels" / "train").glob("*.txt"):
        labels.append(p)
    for p in (out / "labels" / "val").glob("*.txt"):
        labels.append(p)
    return labels

def test_single_unifies_to_class_zero(tmp_path):
    src = tmp_path / "src"
    _make_session_with_mixed_classes(src / "sess", n=6)
    out = tmp_path / "out_single"
    result = prepare_dataset(src, out, val_fraction=0.2, block_size=2, seed=0, dry_run=False, force=False, classes="single")
    assert result["created"] is True
    assert result["classes"] == "single"
    # Todas las cajas destino deben ser clase 0
    for lbl in _read_out_labels(out):
        text = lbl.read_text(encoding="utf-8")
        boxes = parse_label_text(text)
        for b in boxes:
            assert b.cls == 0, f"{lbl} tiene clase {b.cls} !=0 en modo single"

def test_two_no_cambia(tmp_path):
    src = tmp_path / "src"
    _make_session_with_mixed_classes(src / "sess", n=6)
    # guardar originales para comparar
    orig_texts = {p.name: p.read_text(encoding="utf-8") for p in (src / "sess").glob("*.txt")}
    out = tmp_path / "out_two"
    result = prepare_dataset(src, out, val_fraction=0.2, block_size=2, seed=0, dry_run=False, force=False, classes="two")
    assert result["created"] is True
    assert result["classes"] == "two"
    assert result["dedup_removed"] == 0  # two no deduplica
    # Cada label destino debe coincidir exactamente con origen (copia)
    for lbl in _read_out_labels(out):
        orig = orig_texts[lbl.name]
        dest = lbl.read_text(encoding="utf-8")
        assert dest == orig, f"{lbl.name} modificado en modo two"

def test_yaml_single_one_class(tmp_path):
    src = tmp_path / "src"
    _make_session_with_mixed_classes(src / "sess", n=4)
    out_single = tmp_path / "out_s"
    prepare_dataset(src, out_single, val_fraction=0.2, block_size=2, seed=0, dry_run=False, force=False, classes="single")
    y = yaml.safe_load((out_single / "dataset.yaml").read_text(encoding="utf-8"))
    assert y["nc"] == 1
    # names puede ser {0: player} con clave int 0
    assert y["names"][0] == "player" or y["names"]["0"] == "player"
    assert len(y["names"]) == 1

    out_two = tmp_path / "out_t"
    prepare_dataset(src, out_two, val_fraction=0.2, block_size=2, seed=0, dry_run=False, force=False, classes="two")
    y2 = yaml.safe_load((out_two / "dataset.yaml").read_text(encoding="utf-8"))
    assert y2["nc"] == 2
    assert y2["names"][0] == "ct" or y2["names"]["0"] == "ct"
    assert y2["names"][1] == "t" or y2["names"]["1"] == "t"

def test_originales_intactos_single(tmp_path):
    src = tmp_path / "src"
    _make_session_with_mixed_classes(src / "sess", n=4)
    orig_before = {p.name: p.read_text(encoding="utf-8") for p in (src / "sess").glob("*.txt")}
    out = tmp_path / "out"
    prepare_dataset(src, out, val_fraction=0.2, block_size=2, seed=0, dry_run=False, force=False, classes="single")
    orig_after = {p.name: p.read_text(encoding="utf-8") for p in (src / "sess").glob("*.txt")}
    assert orig_before == orig_after, "Los .txt originales en data/frames no deben modificarse"

def test_dedup_iou_single(tmp_path):
    src = tmp_path / "src"
    sess = src / "sess"
    sess.mkdir(parents=True, exist_ok=True)
    # Crear 2 imagenes; la primera con 2 cajas casi identicas de distinta clase -> tras unificar duplicado IoU>0.9
    for i in range(2):
        img = np.zeros((64, 64, 3), dtype=np.uint8)
        cv2.imwrite(str(sess / f"frame_{i:06d}.jpg"), img)
    # frame 0: dos cajas superpuestas (mismo bbox) con clases distintas
    (sess / "frame_000000.txt").write_text("0 0.5 0.5 0.2 0.2\n1 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    # frame 1: caja unica
    (sess / "frame_000001.txt").write_text("0 0.3 0.3 0.1 0.1\n", encoding="utf-8")

    out = tmp_path / "out"
    result = prepare_dataset(src, out, val_fraction=0.5, block_size=1, seed=0, dry_run=False, force=False, classes="single")
    assert result["dedup_removed"] == 1, f"Debe eliminar 1 duplicada, got {result['dedup_removed']}"
    # Verificar que el label destino de frame_000000 tiene solo 1 caja
    dest_labels = list((out / "labels" / "train").glob("*.txt")) + list((out / "labels" / "val").glob("*.txt"))
    found = None
    for p in dest_labels:
        if p.name == "frame_000000.txt":
            found = p
            break
    assert found is not None
    boxes = parse_label_text(found.read_text(encoding="utf-8"))
    assert len(boxes) == 1
    assert boxes[0].cls == 0

def test_dataset_stats_single_player_total(tmp_path):
    src = tmp_path / "src"
    sess = src / "sess"
    _make_session_with_mixed_classes(sess, n=6)
    # stats two
    info_two = dataset_stats(src, classes="two")
    # info_two debe tener boxes_per_class con ct y t
    assert info_two["total_boxes"] == sum(info_two["boxes_per_class"].values())
    # stats single
    info_single = dataset_stats(src, classes="single")
    assert "player_total" in info_single
    assert info_single["player_total"] == info_two["total_boxes"]

def test_detector_names_resolved_single(tmp_path):
    """Verificar que yolo_results_to_detections resuelve names dinamicos."""
    from cs2bot.vision.detector import yolo_results_to_detections, _resolve_name

    # Simular resultado ultralytics con .names = {0: player}
    class FakeBox:
        def __init__(self, cls, conf, xyxy):
            self.cls = cls
            self.conf = conf
            self.xyxy = xyxy

    class FakeBoxes:
        def __init__(self, boxes):
            self._boxes = boxes
            # exponer como tensores vectoriales para la rama principal
            self.cls = [b.cls for b in boxes]
            self.conf = [b.conf for b in boxes]
            self.xyxy = [b.xyxy for b in boxes]
        def __len__(self):
            return len(self._boxes)

    class FakeResult:
        def __init__(self, boxes, names):
            self.boxes = FakeBoxes(boxes)
            self.names = names

    boxes = [FakeBox(0, 0.9, [10, 10, 50, 50])]
    res_single = [FakeResult(boxes, {0: "player"})]
    dets = yolo_results_to_detections(res_single, names=None)
    assert dets[0].name == "player"
    assert dets[0].cls == 0
    # Resolver con lista
    assert _resolve_name(0, ["player"]) == "player"
    assert _resolve_name(0, {0: "ct", 1: "t"}) == "ct"
