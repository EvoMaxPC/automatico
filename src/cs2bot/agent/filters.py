"""NMS, filtrado por confianza y zonas (Bloque A)."""

from __future__ import annotations

from cs2bot.vision.detector import Detection


def iou(a: Detection, b: Detection) -> float:
    """IoU entre dos detecciones."""
    inter_x1 = max(a.x1, b.x1)
    inter_y1 = max(a.y1, b.y1)
    inter_x2 = min(a.x2, b.x2)
    inter_y2 = min(a.y2, b.y2)
    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0
    inter = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    area_a = max(0.0, a.x2 - a.x1) * max(0.0, a.y2 - a.y1)
    area_b = max(0.0, b.x2 - b.x1) * max(0.0, b.y2 - b.y1)
    union = area_a + area_b - inter
    if union <= 0:
        return 0.0
    return inter / union


def iomin(a: Detection, b: Detection) -> float:
    """IoMin = intersección / área de la menor. Para contención."""
    inter_x1 = max(a.x1, b.x1)
    inter_y1 = max(a.y1, b.y1)
    inter_x2 = min(a.x2, b.x2)
    inter_y2 = min(a.y2, b.y2)
    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0
    inter = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    area_a = max(0.0, a.x2 - a.x1) * max(0.0, a.y2 - a.y1)
    area_b = max(0.0, b.x2 - b.x1) * max(0.0, b.y2 - b.y1)
    smaller = min(area_a, area_b)
    if smaller <= 0:
        return 0.0
    return inter / smaller


def filter_by_conf(dets: list[Detection], thresh: float) -> list[Detection]:
    """Filtra por confianza mínima."""
    return [d for d in dets if d.conf >= thresh]


def filter_by_zones(
    dets: list[Detection],
    zones: list[list[float]],
    frame_w: int,
    frame_h: int,
) -> list[Detection]:
    """Elimina detecciones cuyo centro cae en una zona normalizada.

    Una zona es [x0,y0,x1,y1] en 0..1. El centro (cx,cy) se normaliza por W/H.
    """
    if not zones:
        return dets
    out: list[Detection] = []
    for d in dets:
        cx = (d.x1 + d.x2) / 2.0
        cy = (d.y1 + d.y2) / 2.0
        nx = cx / frame_w if frame_w else 0
        ny = cy / frame_h if frame_h else 0
        ignored = False
        for x0, y0, x1, y1 in zones:
            if x0 <= nx <= x1 and y0 <= ny <= y1:
                ignored = True
                break
        if not ignored:
            out.append(d)
    return out


def nms(dets: list[Detection], iou_thresh: float = 0.5) -> list[Detection]:
    """Non-Maximum Suppression por IoU. Ordena por conf descendente."""
    if not dets:
        return []
    # ordenar por conf descendente
    sorted_dets = sorted(dets, key=lambda d: d.conf, reverse=True)
    keep: list[Detection] = []
    suppressed = [False] * len(sorted_dets)
    for i, det in enumerate(sorted_dets):
        if suppressed[i]:
            continue
        keep.append(det)
        for j in range(i + 1, len(sorted_dets)):
            if suppressed[j]:
                continue
            if iou(det, sorted_dets[j]) > iou_thresh:
                suppressed[j] = True
    return keep


def suppress_contained(dets: list[Detection], iomin_thresh: float = 0.8) -> list[Detection]:
    """Elimina la menor si está casi toda dentro de otra mayor (IoMin>thresh).

    Itera por área descendente: la mayor se queda, la menor contenida se suprime.
    """
    if not dets:
        return []
    # ordenar por área descendente, luego conf
    def area(d: Detection) -> float:
        return max(0.0, d.x2 - d.x1) * max(0.0, d.y2 - d.y1)

    sorted_dets = sorted(dets, key=lambda d: (area(d), d.conf), reverse=True)
    keep: list[Detection] = []
    for cand in sorted_dets:
        contained = False
        for kept in keep:
            # si cand está contenida en kept (kept es mayor)
            if iomin(cand, kept) > iomin_thresh:
                # cand es la menor, kept es mayor
                contained = True
                break
        if not contained:
            keep.append(cand)
    # restaurar orden por conf descendente para consistencia
    keep.sort(key=lambda d: d.conf, reverse=True)
    return keep


def apply_filters(
    dets: list[Detection],
    frame_w: int,
    frame_h: int,
    conf_thresh: float,
    zones: list[list[float]],
    nms_thresh: float = 0.5,
    contain_thresh: float = 0.8,
) -> list[Detection]:
    """Pipeline completo: conf -> zonas -> NMS -> contenidas."""
    dets = filter_by_conf(dets, conf_thresh)
    dets = filter_by_zones(dets, zones, frame_w, frame_h)
    dets = nms(dets, nms_thresh)
    dets = suppress_contained(dets, contain_thresh)
    return dets
