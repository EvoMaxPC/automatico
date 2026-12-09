"""Tracker simple por IoU (Bloque A)."""

from __future__ import annotations

from dataclasses import dataclass, field
import time

from cs2bot.vision.detector import Detection
from cs2bot.agent.filters import iou


@dataclass
class Track:
    id: int
    det: Detection
    hits: int = 1  # frames consecutivos con match
    misses: int = 0  # frames sin match
    confirmed: bool = False
    age: int = 1
    last_update_t: float = 0.0
    vel_x: float = 0.0
    vel_y: float = 0.0
    _last_cx: float | None = None
    _last_cy: float | None = None
    _last_t: float | None = None


class Tracker:
    """Tracker IoU simple."""

    def __init__(
        self,
        conf_acquire: float = 0.45,
        conf_keep: float = 0.30,
        confirm_frames: int = 2,
        lost_frames: int = 6,
        iou_thresh: float = 0.3,
        clock=time.monotonic,
    ):
        self.conf_acquire = conf_acquire
        self.conf_keep = conf_keep
        self.confirm_frames = confirm_frames
        self.lost_frames = lost_frames
        self.iou_thresh = iou_thresh
        self._clock = clock
        self._tracks: list[Track] = []
        self._next_id = 1
        self._current_target_id: int | None = None
        self._last_switch_t: float = 0.0

    @property
    def tracks(self) -> list[Track]:
        return list(self._tracks)

    @property
    def confirmed_tracks(self) -> list[Track]:
        return [t for t in self._tracks if t.confirmed]

    def update(self, dets: list[Detection]) -> list[Track]:
        """Actualiza con nuevas detecciones, retorna tracks vigentes."""
        now = self._clock()
        # filtrar por conf para iniciar tracks: solo si >= conf_acquire puede crear track
        # pero para matching usamos conf_keep?
        # Asignación greedy por IoU
        # Matriz IoU tracks vs dets
        if not self._tracks:
            # crear tracks nuevos
            for d in dets:
                if d.conf >= self.conf_acquire:
                    tr = Track(id=self._next_id, det=d, hits=1, misses=0, confirmed=(1 >= self.confirm_frames), last_update_t=now)
                    try:
                        cx,cy=d.center
                        tr._last_cx=cx; tr._last_cy=cy; tr._last_t=now
                    except Exception:
                        pass
                    if tr.confirmed:
                        pass
                    else:
                        tr.confirmed = tr.hits >= self.confirm_frames
                    self._next_id += 1
                    self._tracks.append(tr)
            return self.tracks

        # Si hay tracks y dets, hacer matching
        # Construir lista de candidatos
        # Usamos greedy: para cada det, encontrar track con mayor IoU no asignado
        track_matched = [False] * len(self._tracks)
        det_matched = [False] * len(dets)
        # ordenar dets por conf descendente para priorizar
        det_indices = sorted(range(len(dets)), key=lambda i: dets[i].conf, reverse=True)
        matches: list[tuple[int, int]] = []  # (track_idx, det_idx)
        for di in det_indices:
            best_iou = 0
            best_ti = -1
            for ti, tr in enumerate(self._tracks):
                if track_matched[ti]:
                    continue
                cur_iou = iou(tr.det, dets[di])
                if cur_iou > best_iou and cur_iou >= self.iou_thresh:
                    best_iou = cur_iou
                    best_ti = ti
            if best_ti >= 0:
                matches.append((best_ti, di))
                track_matched[best_ti] = True
                det_matched[di] = True

        # Actualizar tracks matched
        for ti, di in matches:
            tr = self._tracks[ti]
            d = dets[di]
            # verificar conf_keep para mantener confirmación?
            # Si track ya confirmado, puede tolerar conf_keep; si no, necesita conf_acquire?
            # Spec: "Una pista se confirma tras confirm_frames frames consecutivos con conf>=conf_acquire en el primer frame (después alcanza conf_keep)"
            # Interpretamos: primer frame necesita acquire, siguientes necesitan keep
            # Entonces si hits==0 (nuevo) necesita acquire, else keep
            # Para track existente, si d.conf < conf_keep, considerarlo como no match? O mantener pero no incrementar hits?
            # Simplificamos: si d.conf < conf_keep entonces tratar como miss (no confirmar)
            # pero para robustez, si ya confirmado, permitir keep; si no confirmado, exigir acquire?
            # Implementamos: if not tr.confirmed and d.conf < self.conf_acquire: then no match (but we already matched)
            # Mejor: si not confirmed y d.conf < acquire, no incrementar hits (mantener misses)
            if not tr.confirmed:
                if d.conf < self.conf_acquire:
                    # no progresa
                    tr.misses += 1
                    continue
            else:
                if d.conf < self.conf_keep:
                    # pérdida temporal
                    tr.misses += 1
                    continue
            # velocidad suavizada
            try:
                from cs2bot.agent.aim import aim_point as _ap
                # usar aim_point con 0.15 para consistencia
                cur_cx, cur_cy = d.center
                prev_cx = tr.det.center[0] if hasattr(tr.det, 'center') else (tr.det.x1+tr.det.x2)/2
                prev_cy = tr.det.center[1] if hasattr(tr.det, 'center') else (tr.det.y1+tr.det.y2)/2
                # si tenemos último tiempo, calcular vel
                dt = now - (tr._last_t if tr._last_t is not None else now)
                if dt > 0.001:
                    vx_raw = (cur_cx - (tr._last_cx if tr._last_cx is not None else prev_cx)) / dt
                    vy_raw = (cur_cy - (tr._last_cy if tr._last_cy is not None else prev_cy)) / dt
                    alpha=0.5
                    tr.vel_x = tr.vel_x* (1-alpha) + vx_raw*alpha if tr.hits>0 else vx_raw
                    tr.vel_y = tr.vel_y* (1-alpha) + vy_raw*alpha if tr.hits>0 else vy_raw
                tr._last_cx = cur_cx
                tr._last_cy = cur_cy
                tr._last_t = now
            except Exception:
                pass
            tr.det = d
            tr.hits += 1
            tr.misses = 0
            tr.age += 1
            tr.last_update_t = now
            if not tr.confirmed and tr.hits >= self.confirm_frames:
                tr.confirmed = True

        # Tracks no matched: incrementar misses
        for ti, tr in enumerate(self._tracks):
            if ti not in [m[0] for m in matches]:
                tr.misses += 1
                tr.hits = 0  # romper racha
                tr.age += 1

        # Eliminar tracks perdidos
        self._tracks = [t for t in self._tracks if t.misses < self.lost_frames]

        # Crear nuevos tracks para dets no matched
        for di, matched in enumerate(det_matched):
            if not matched:
                d = dets[di]
                if d.conf >= self.conf_acquire:
                    tr = Track(id=self._next_id, det=d, hits=1, misses=0, confirmed=(1 >= self.confirm_frames), last_update_t=now)
                    try:
                        cx,cy=d.center
                        tr._last_cx=cx; tr._last_cy=cy; tr._last_t=now
                    except Exception:
                        pass
                    if tr.hits >= self.confirm_frames:
                        tr.confirmed = True
                    self._next_id += 1
                    self._tracks.append(tr)

        return self.tracks

    def select_target(
        self,
        crosshair_xy: list[int],
        aim_height_frac: float,
        hysteresis_frac: float = 0.30,
        switch_target_px: int | None = None,
        target_hold_s: float | None = None,
        clock=None,
    ) -> Track | None:
        """Selecciona blanco confirmado más cercano con histéresis y preferencia caja grande."""
        if not self.confirmed_tracks:
            return None
        # función distancia y area
        def dist(t: Track) -> float:
            from cs2bot.agent.aim import aim_point
            ax, ay = aim_point(t.det, aim_height_frac)
            dx = ax - crosshair_xy[0]
            dy = ay - crosshair_xy[1]
            return (dx * dx + dy * dy) ** 0.5
        def area(t: Track) -> float:
            return max(0.0, t.det.width) * max(0.0, t.det.height)
        # candidatos ordenados por distancia
        candidates = sorted(self.confirmed_tracks, key=lambda t: dist(t))
        # preferencia caja grande si dentro de switch_target_px
        if switch_target_px is not None and switch_target_px>0:
            within = [c for c in candidates if dist(c) < switch_target_px]
            if len(within) >= 2:
                # entre los cercanos, preferir mayor area
                within_sorted = sorted(within, key=lambda t: area(t), reverse=True)
                # elegir largest within, pero mantener lógica histéresis posterior
                # reemplaza best por largest within
                best = within_sorted[0]
            else:
                best = candidates[0]
        else:
            best = candidates[0]
        if self._current_target_id is None:
            self._current_target_id = best.id
            if target_hold_s is not None:
                try:
                    self._last_switch_t = (clock or self._clock)()
                except Exception:
                    self._last_switch_t = 0.0
            return best
        current = next((t for t in self._tracks if t.id == self._current_target_id and t.confirmed), None)
        if current is None:
            self._current_target_id = best.id
            if target_hold_s is not None:
                try:
                    self._last_switch_t = (clock or self._clock)()
                except Exception:
                    pass
            return best
        # histéresis temporal: no cambiar si hold no expiró
        if target_hold_s is not None and target_hold_s>0:
            try:
                now = (clock or self._clock)()
                last = getattr(self, '_last_switch_t', 0.0)
                if (now - last) < target_hold_s:
                    # mantener salvo que best sea mucho más cerca (30%) y además distinto
                    d_best = dist(best)
                    d_curr = dist(current)
                    if best.id != current.id and d_best < d_curr * (1 - hysteresis_frac):
                        # permitir switch si es mucho más cerca incluso en hold
                        self._current_target_id = best.id
                        self._last_switch_t = now
                        return best
                    return current
            except Exception:
                pass
        # histéresis estándar
        d_best = dist(best)
        d_curr = dist(current)
        if best.id != current.id and d_best < d_curr * (1 - hysteresis_frac):
            self._current_target_id = best.id
            try:
                if target_hold_s is not None:
                    self._last_switch_t = (clock or self._clock)()
            except Exception:
                pass
            return best
        return current

    def set_current_target(self, track_id: int | None):
        self._current_target_id = track_id

    def clear(self):
        self._tracks.clear()
        self._next_id = 1
        self._current_target_id = None
