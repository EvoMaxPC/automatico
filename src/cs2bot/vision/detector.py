"""Detector YOLO con backend desacoplado."""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Protocol, Callable

import numpy as np
from numpy.typing import NDArray

from cs2bot.vision.classes import CLASS_NAMES
from cs2bot.capture.fps import FPSMeter


@dataclass(frozen=True)
class Detection:
    """Detección en píxeles del frame de entrada."""

    cls: int
    name: str
    conf: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def center(self) -> tuple[float, float]:
        """(cx, cy) centro de la caja."""
        return (self.x1 + self.width / 2.0, self.y1 + self.height / 2.0)


def aim_point(det: Detection, head_fraction: float = 0.15) -> tuple[float, float]:
    """Punto aproximado de la cabeza dentro de la caja.

    Heurística simple: cx, y1 + head_fraction * height.
    """
    cx = det.center[0]
    y = det.y1 + head_fraction * det.height
    return (cx, y)


class DetectorBackend(Protocol):
    def predict(self, frame_bgr: NDArray[np.uint8]) -> list[Detection]:  # type: ignore
        ...


def _resolve_name(cls_id: int, names=None) -> str:
    """Resuelve nombre de clase desde names (dict/list) o CLASS_NAMES."""
    if names is not None:
        if isinstance(names, dict):
            # claves pueden ser int o str
            if cls_id in names:
                return str(names[cls_id])
            if str(cls_id) in names:
                return str(names[str(cls_id)])
            return str(cls_id)
        if isinstance(names, (list, tuple)):
            if 0 <= cls_id < len(names):
                return str(names[cls_id])
            return str(cls_id)
    # fallback a CLASS_NAMES
    if 0 <= cls_id < len(CLASS_NAMES):
        return CLASS_NAMES[cls_id]
    return str(cls_id)


def yolo_results_to_detections(results, names=None) -> list[Detection]:
    """Convierte resultados de ultralytics YOLO a Detection.

    Función pura testeable con objetos falsos que tengan estructura similar a:
    results[0].boxes con atributos cls, conf, xyxy (o iterables).
    Cada box debe exponer .cls, .conf, .xyxy con valores escalares/vectores.
    Soporta tanto tensores torch como numpy.
    Si results[0] tiene .names o se pasa names explícito, se usa para resolver nombres.
    """
    detections: list[Detection] = []
    if results is None:
        return detections
    for res in results:
        boxes = getattr(res, "boxes", None)
        if boxes is None:
            continue
        # boxes puede ser None o iterable
        # Intentar iterar
        try:
            # ultralytics Boxes tiene len y se puede iterar
            # Si tiene .xyxy, .cls, .conf como tensores, iteramos por índice
            n = len(boxes) if hasattr(boxes, "__len__") else 0
            if n == 0:
                continue
            # Si boxes tiene atributos xyxy como tensor (N,4), manejarlo
            # Intentar acceder a boxes.xyxy, boxes.cls, boxes.conf
            xyxy_all = getattr(boxes, "xyxy", None)
            cls_all = getattr(boxes, "cls", None)
            conf_all = getattr(boxes, "conf", None)
            # Intentar inferir names desde results si no se pasaron
            effective_names = names
            if effective_names is None:
                # Buscar en primer resultado
                for r in results:
                    if hasattr(r, "names") and getattr(r, "names"):
                        effective_names = getattr(r, "names")
                        break
            # Si son tensores/vectores y podemos iterar por índice, usamos eso
            if xyxy_all is not None and cls_all is not None and conf_all is not None:
                try:
                    # Intentar iterar por índice
                    for i in range(len(xyxy_all)):
                        # xyxy puede ser tensor
                        xy = xyxy_all[i]
                        # convertir a float
                        try:
                            # si es tensor, convertir
                            x1 = float(xy[0].item() if hasattr(xy[0], "item") else xy[0])
                            y1 = float(xy[1].item() if hasattr(xy[1], "item") else xy[1])
                            x2 = float(xy[2].item() if hasattr(xy[2], "item") else xy[2])
                            y2 = float(xy[3].item() if hasattr(xy[3], "item") else xy[3])
                            c = int(cls_all[i].item() if hasattr(cls_all[i], "item") else int(cls_all[i]))
                            cf = float(conf_all[i].item() if hasattr(conf_all[i], "item") else float(conf_all[i]))
                        except Exception:
                            continue
                        name = _resolve_name(c, effective_names)
                        detections.append(Detection(cls=c, name=name, conf=cf, x1=x1, y1=y1, x2=x2, y2=y2))
                    continue
                except Exception:
                    pass
            # Fallback: iterar directamente sobre boxes (cada box individual)
            for box in boxes:
                try:
                    # Cada box puede tener xyxy, cls, conf
                    xyxy = getattr(box, "xyxy", None)
                    cls_v = getattr(box, "cls", None)
                    conf_v = getattr(box, "conf", None)
                    if xyxy is None or cls_v is None or conf_v is None:
                        # intentar como tupla/dict
                        continue
                    # xyxy puede ser [[x1,y1,x2,y2]] o [x1,y1,x2,y2]
                    # Normalizar
                    # Si xyxy es tensor/array, tomar primer elemento si 2D
                    if hasattr(xyxy, "cpu"):
                        xyxy = xyxy.cpu().numpy()
                    if hasattr(xyxy, "__len__") and len(xyxy) > 0:
                        # Si es lista de listas, tomar primera
                        first = xyxy[0] if isinstance(xyxy[0], (list, tuple)) or hasattr(xyxy[0], "__len__") else xyxy
                        # si first sigue siendo lista/tupla de 4, usarla
                        # si xyxy es array 2D, usar fila 0
                        try:
                            # intentar desempaquetar
                            if hasattr(first, "__len__") and len(first) == 4:
                                x1, y1, x2, y2 = map(float, first)
                            else:
                                x1, y1, x2, y2 = map(float, xyxy)
                        except Exception:
                            continue
                    else:
                        continue
                    # cls/conf pueden ser tensores
                    if hasattr(cls_v, "item"):
                        cls_v = cls_v.item()
                    if hasattr(conf_v, "item"):
                        conf_v = conf_v.item()
                    # cls_v puede ser array con un elemento
                    if hasattr(cls_v, "__len__") and not isinstance(cls_v, (str, bytes)):
                        try:
                            cls_v = cls_v[0]
                        except Exception:
                            pass
                    if hasattr(conf_v, "__len__") and not isinstance(conf_v, (str, bytes)):
                        try:
                            conf_v = conf_v[0]
                        except Exception:
                            pass
                    c = int(cls_v)
                    cf = float(conf_v)
                    # Inferir names si no se pasó
                    effective_names = names
                    if effective_names is None:
                        for r in results:
                            if hasattr(r, "names") and getattr(r, "names"):
                                effective_names = getattr(r, "names")
                                break
                    name = _resolve_name(c, effective_names)
                    detections.append(Detection(cls=c, name=name, conf=cf, x1=x1, y1=y1, x2=x2, y2=y2))
                except Exception:
                    continue
        except Exception:
            continue
    return detections


# Alternativa simple para tests con objetos falsos que tienen .cls,.conf,.xyxy directos
def parse_boxes_to_detections(boxes, names=None) -> list[Detection]:
    """Helper para convertir lista de boxes falsos con atributos simples."""
    out: list[Detection] = []
    for b in boxes:
        try:
            x1, y1, x2, y2 = b.xyxy if hasattr(b, "xyxy") else b["xyxy"]
            cls = b.cls if hasattr(b, "cls") else b["cls"]
            conf = b.conf if hasattr(b, "conf") else b["conf"]
            c = int(cls)
            name = _resolve_name(c, names)
            out.append(Detection(cls=c, name=name, conf=float(conf), x1=float(x1), y1=float(y1), x2=float(x2), y2=float(y2)))
        except Exception:
            continue
    return out


class UltralyticsBackend:
    """Backend que usa ultralytics YOLO."""

    def __init__(
        self,
        weights: str | None = None,
        imgsz: int = 640,
        conf: float = 0.25,
        iou: float = 0.45,
        device: str = "auto",
    ) -> None:
        self.weights = weights or "yolov8n.pt"
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou
        self.device = device
        self._model = None
        self._resolved_device: str | None = None

    def _resolve_device(self) -> str:
        if self.device != "auto":
            return self.device
        # perezoso
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                return "0"
            return "cpu"
        except Exception:
            return "cpu"

    def _load(self):
        if self._model is not None:
            return self._model
        try:
            from ultralytics import YOLO  # type: ignore
        except ImportError as exc:
            raise ImportError('Falta el extra de visión. Instalá con: pip install -e ".[vision]"') from exc
        try:
            self._model = YOLO(self.weights)
        except Exception as exc:
            if "openvino" in str(exc).lower():
                raise ImportError("Falta openvino para inferencia. Instalá con: pip install openvino") from exc
            raise
        self._resolved_device = self._resolve_device()
        return self._model

    def predict(self, frame_bgr: NDArray[np.uint8]) -> list[Detection]:
        model = self._load()
        device = self._resolved_device or self._resolve_device()
        try:
            results = model.predict(
                frame_bgr, verbose=False, conf=self.conf, iou=self.iou, imgsz=self.imgsz, device=device
            )
        except Exception as exc:
            if "openvino" in str(exc).lower():
                raise ImportError("Falta openvino para inferencia. Instalá con: pip install openvino") from exc
            raise
        names = getattr(model, "names", None)
        if names is None:
            for r in results or []:
                if hasattr(r, "names") and getattr(r, "names"):
                    names = getattr(r, "names")
                    break
        return yolo_results_to_detections(results, names=names)


class Detector:
    """Envoltorio que mide latencia."""

    def __init__(
        self,
        backend: DetectorBackend,
        latency_window: int = 30,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.backend = backend
        self._clock = clock
        self._latencies: deque[float] = deque(maxlen=max(1, latency_window))
        self.last_latency_ms: float = 0.0
        self.avg_latency_ms: float = 0.0
        # reusar FPSMeter para throughput
        self._fps_meter = FPSMeter(window=latency_window, clock=clock)

    @property
    def fps(self) -> float:
        return self._fps_meter.fps

    def predict(self, frame_bgr: NDArray[np.uint8]) -> list[Detection]:
        t0 = self._clock()
        dets = self.backend.predict(frame_bgr)
        t1 = self._clock()
        latency = (t1 - t0) * 1000.0
        self.last_latency_ms = latency
        self._latencies.append(latency)
        if self._latencies:
            self.avg_latency_ms = sum(self._latencies) / len(self._latencies)
        self._fps_meter.tick()
        return dets


def filter_detections(
    dets: list[Detection], min_conf: float, min_size_px: int = 8
) -> list[Detection]:
    """Filtra por confianza y tamaño mínimo."""
    out: list[Detection] = []
    for d in dets:
        if d.conf < min_conf:
            continue
        if d.width < min_size_px or d.height < min_size_px:
            continue
        out.append(d)
    return out

