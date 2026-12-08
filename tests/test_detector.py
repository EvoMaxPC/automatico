"""Tests Detection, aim_point, filter, conversion, Detector."""
import time
import numpy as np
from cs2bot.vision.detector import Detection, aim_point, filter_detections, yolo_results_to_detections, Detector, parse_boxes_to_detections
from cs2bot.vision.classes import CLASS_NAMES


def test_detection_properties():
    d = Detection(cls=0, name="ct", conf=0.9, x1=10, y1=20, x2=50, y2=80)
    assert d.width == 40
    assert d.height == 60
    assert d.center == (30.0, 50.0)


def test_aim_point_default():
    d = Detection(cls=1, name="t", conf=0.8, x1=0, y1=0, x2=100, y2=200)
    x, y = aim_point(d)
    # cx=50, y1+0.15*200=30
    assert x == 50
    assert y == 30


def test_aim_point_custom():
    d = Detection(cls=0, name="ct", conf=0.5, x1=10, y1=10, x2=110, y2=110)
    x, y = aim_point(d, head_fraction=0.5)
    assert x == 60
    assert y == 10 + 0.5 * 100


def test_filter_conf_and_size():
    dets = [
        Detection(0, "ct", 0.9, 0, 0, 100, 100),
        Detection(1, "t", 0.1, 0, 0, 100, 100),
        Detection(0, "ct", 0.8, 0, 0, 5, 5),  # tiny
    ]
    out = filter_detections(dets, min_conf=0.5, min_size_px=8)
    assert len(out) == 1
    assert out[0].conf == 0.9

    out2 = filter_detections(dets, min_conf=0.05, min_size_px=8)
    assert len(out2) == 2  # tiny filtered still

    out3 = filter_detections(dets, min_conf=0.05, min_size_px=2)
    assert len(out3) == 3


def test_parse_yolo_results_fake_vectorized():
    # Simular ultralytics Boxes vectorizado
    class FakeBoxes:
        def __init__(self):
            self.xyxy = np.array([[10, 10, 50, 50], [60, 60, 100, 100]], dtype=np.float32)
            self.cls = np.array([0, 1], dtype=np.float32)
            self.conf = np.array([0.9, 0.8], dtype=np.float32)

        def __len__(self):
            return 2

    class FakeResult:
        def __init__(self):
            self.boxes = FakeBoxes()

    dets = yolo_results_to_detections([FakeResult()])
    assert len(dets) == 2
    assert dets[0].cls == 0 and dets[0].name == "ct"
    assert dets[1].cls == 1 and dets[1].name == "t"
    assert dets[0].x1 == 10 and dets[0].y1 == 10


def test_parse_yolo_results_fake_per_box():
    class FakeBox:
        def __init__(self, cls, conf, xyxy):
            self.cls = cls
            self.conf = conf
            self.xyxy = xyxy

    class FakeResult:
        def __init__(self, boxes):
            self.boxes = boxes

    boxes = [FakeBox(0, 0.95, [0, 0, 10, 10]), FakeBox(1, 0.5, [20, 20, 30, 30])]
    dets = yolo_results_to_detections([FakeResult(boxes)])
    assert len(dets) == 2
    assert dets[0].conf == 0.95

    # parse_boxes_to_detections helper
    dets2 = parse_boxes_to_detections(boxes)
    assert len(dets2) == 2


def test_detection_edge_zero_size():
    d = Detection(0, "ct", 0.5, 10, 10, 10, 10)
    assert d.width == 0
    assert d.height == 0
    assert d.center == (10, 10)
    # filter should remove
    assert filter_detections([d], min_conf=0.1, min_size_px=8) == []


class FakeBackend:
    def __init__(self, latency=0.0):
        self.calls = 0

    def predict(self, frame_bgr):
        self.calls += 1
        return [Detection(0, "ct", 0.9, 0, 0, 10, 10)]


def test_detector_latencies():
    # clock fake
    t = [0.0]

    def clock():
        return t[0]

    backend = FakeBackend()
    det = Detector(backend, latency_window=5, clock=clock)
    frame = np.zeros((10, 10, 3), dtype=np.uint8)

    # simulate time progression
    t[0] = 0.0
    # predict will call clock twice: t0 and t1
    # we need to advance clock between calls: use side effect
    orig_clock = clock
    calls = []

    def clock_adv():
        # each call advances by 0.01s = 10ms
        calls.append(t[0])
        val = t[0]
        t[0] += 0.01
        return val

    det2 = Detector(backend, latency_window=3, clock=clock_adv)
    out = det2.predict(frame)
    assert len(out) == 1
    assert det2.last_latency_ms == 10.0
    assert det2.avg_latency_ms == 10.0

    # second predict
    out2 = det2.predict(frame)
    assert det2.avg_latency_ms == 10.0
    # check that backend called
    assert backend.calls == 2

