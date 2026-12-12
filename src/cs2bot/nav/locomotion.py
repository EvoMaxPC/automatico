"""Locomotion: control de movimiento via navmesh."""
from __future__ import annotations
import math
import time
from typing import List, Tuple, Optional, Any

from cs2bot.control.controller import MAX_MOUSE_STEP, MAX_MOUSE_STEP_STUCK

def _normalize_angle(err: float) -> float:
    # error in [-180,180]
    while err > 180:
        err -= 360
    while err < -180:
        err += 360
    return err

def _yaw_to_target(ax: float, ay: float, bx: float, by: float) -> float:
    dx = bx - ax
    dy = by - ay
    # CS 0=+X 90=+Y matches atan2
    return math.degrees(math.atan2(dy, dx))

def _extract_pos(pos: Any) -> Tuple[float,float,float,float]:
    """Return (x,y,z,yaw). pos can be tuple (x,y,z,yaw) or (x,y,z) with yaw 0, or dict/obj."""
    yaw = 0.0
    x=y=z=0.0
    if isinstance(pos, (list, tuple)):
        if len(pos) >= 4:
            x,y,z,yaw = float(pos[0]), float(pos[1]), float(pos[2]), float(pos[3])
        elif len(pos) == 3:
            x,y,z = float(pos[0]), float(pos[1]), float(pos[2])
            yaw = 0.0
        else:
            raise ValueError(f"pos tuple len {len(pos)}")
    elif isinstance(pos, dict):
        x = float(pos.get('x', pos.get('pos_x', 0)))
        y = float(pos.get('y', pos.get('pos_y', 0)))
        z = float(pos.get('z', pos.get('pos_z', 0)))
        yaw = float(pos.get('yaw', pos.get('pos_yaw', 0)))
    else:
        # object with attributes
        try:
            x = float(getattr(pos, 'x'))
            y = float(getattr(pos, 'y'))
            z = float(getattr(pos, 'z', 0))
            yaw = float(getattr(pos, 'yaw', getattr(pos, 'pos_yaw', 0)))
        except Exception:
            raise ValueError(f"pos type unknown {pos}")
    return x,y,z,yaw

def _get_counts_per_deg(config) -> float:
    # try to get from config.agent
    cpx = None
    fov = 106.0
    width = 1280
    try:
        # config may be AppConfig
        if hasattr(config, 'agent'):
            cpx = getattr(config.agent, 'counts_per_px_x', None)
            fov = float(getattr(config.agent, 'fov_h_deg', 106.0))
            # width from capture
            if hasattr(config, 'capture'):
                width = int(getattr(config.capture, 'width', 1280))
            else:
                width = int(getattr(config.agent, 'capture_width', 1280))
        elif hasattr(config, 'counts_per_px_x'):
            cpx = getattr(config, 'counts_per_px_x', None)
            fov = float(getattr(config, 'fov_h_deg', 106.0))
            width = int(getattr(config, 'capture_width', 1280))
        else:
            cpx = 4.0
    except Exception:
        cpx = 4.0
    if cpx is None:
        cpx = 4.0
    # deg_to_counts: counts = deg * (width/2 / tan(fov/2 rad)) * cpx / (width?) Actually deg_to_counts does: px_per_deg = (width/2)/tan(fov/2)
    # counts = px * cpx
    # For small deg, px ≈ deg * px_per_deg
    # So counts_per_deg = px_per_deg * cpx
    try:
        import math as _m
        px_per_deg = (width / 2.0) / _m.tan(_m.radians(fov / 2.0)) * _m.pi / 180.0
        return px_per_deg * float(cpx)
    except Exception:
        return 10.0

class Locomotion:
    def __init__(self, controller, config, mesh=None):
        self.controller = controller
        self.config = config
        self.mesh = mesh
        # try to load mesh from config if not provided
        if self.mesh is None:
            try:
                mp = getattr(getattr(config, 'nav', None), 'mesh_path', None)
                if mp:
                    from pathlib import Path
                    p = Path(mp)
                    if p.exists():
                        from .navmesh import load_navmesh
                        eye = float(getattr(getattr(config, 'nav', None), 'eye_height_u', 58.0))
                        self.mesh = load_navmesh(p, eye_height_u=eye)
            except Exception:
                pass
        self._idx = 0
        self._forward_held = False
        self._path: Optional[List[Tuple[float,float,float]]] = None
        self._last_waypoint_neighbors: Optional[int] = None
        self._pauses: List[float] = []  # for testing timing

    def _ensure_forward(self, hold: bool):
        if hold and not self._forward_held:
            try:
                self.controller.key_down("w")
            except Exception:
                pass
            self._forward_held = True
        elif not hold and self._forward_held:
            try:
                self.controller.key_up("w")
            except Exception:
                pass
            self._forward_held = False

    def _pause(self, sec: float):
        self._pauses.append(float(sec))
        # avoid real sleep for FakeBackend (tests)
        try:
            be = getattr(self.controller, '_backend', None)
            if be is not None:
                if be.__class__.__name__ == 'FakeBackend':
                    return
        except Exception:
            pass
        try:
            if hasattr(self.controller, 'pause'):
                self.controller.pause(sec)
                return
        except Exception:
            pass
        try:
            time.sleep(sec)
        except Exception:
            pass

    def _init_estimation(self):
        # estimación online cpd
        self._cpd_nominal = _get_counts_per_deg(self.config)
        self._cpd_est = self._cpd_nominal
        self._cpd_samples: List[Tuple[float,float]] = []  # (cmd_counts, observed_deg)
        self._last_turn_t: float = 0.0
        self._last_turn_counts: int = 0
        self._last_yaw_before: Optional[float] = None

    def _update_cpd_est(self, observed_deg: float):
        # actualizar estimación con última observación, filtrando wrap y viejo
        try:
            if self._last_turn_counts == 0 or self._last_yaw_before is None:
                return
            cmd = float(self._last_turn_counts)
            obs = float(observed_deg)
            # descartar wrap >180 (observado cruza discontinuidad)
            if abs(obs) > 170:
                # posible wrap, descartar
                return
            if abs(obs) < 1e-3:
                return
            # estimar cpd = cmd / obs
            est = abs(cmd / obs) if abs(obs) > 1e-6 else self._cpd_nominal
            # clamp a factores 0.25x-4x nominal
            try:
                min_f = float(getattr(getattr(self.config, 'nav', None), 'cpd_est_min_factor', 0.25))
                max_f = float(getattr(getattr(self.config, 'nav', None), 'cpd_est_max_factor', 4.0))
            except:
                min_f, max_f = 0.25, 4.0
            lo = self._cpd_nominal * min_f
            hi = self._cpd_nominal * max_f
            est = max(lo, min(hi, est))
            # mantener muestras y usar mediana aproximada (promedio ponderado simple)
            self._cpd_samples.append((abs(cmd), est))
            # descartar viejas >10 muestras
            if len(self._cpd_samples) > 10:
                self._cpd_samples = self._cpd_samples[-10:]
            # promedio
            vals = [v for _,v in self._cpd_samples]
            if vals:
                vals.sort()
                self._cpd_est = vals[len(vals)//2]
        except Exception:
            pass

    def _get_effective_cpd(self) -> float:
        try:
            return float(self._cpd_est)
        except:
            return _get_counts_per_deg(self.config)

    def _mouse_turn(self, deg: float, now: float = 0.0, yaw_before: Optional[float] = None):
        # closed-loop: estimar cpd, cap no bloquea 180° en 2.5s, wait new reading handled por caller via _last_turn_t
        # chunk en pasos MAX para no bloquear, permitiendo 180° en 2.5s (≈6FPS => 12°/frame => ~400 counts/frame => 2 pasos de 200 por frame)
        cpd = self._get_effective_cpd() if hasattr(self, '_cpd_est') else _get_counts_per_deg(self.config)
        counts = int(round(deg * cpd))
        if counts == 0:
            return
        # guardar para estimación
        try:
            self._last_turn_t = float(now)
            self._last_turn_counts = int(counts)
            self._last_yaw_before = float(yaw_before) if yaw_before is not None else None
        except:
            pass
        remaining = counts
        chunk_limit = 12  # 12*200=2400 counts ≈71° por tick a 33.7 cpd, factor 0.5 =>35° por tick, 150° en 5 ticks <2.5s
        chunks = 0
        while remaining != 0 and chunks < chunk_limit:
            step = max(-MAX_MOUSE_STEP, min(MAX_MOUSE_STEP, remaining))
            if step == 0:
                break
            try:
                self.controller.mouse_move(step, 0)
            except TypeError:
                try:
                    self.controller.mouse_move(step, 0)
                except:
                    pass
            remaining -= step
            chunks += 1
        # si queda remaining grande (ej 6000 counts para 180°), se completará en próximos ticks
        if not hasattr(self, '_cpd_est'):
            self._init_estimation()

    def _is_intersection(self, waypoint: Tuple[float,float,float]) -> bool:
        # check if waypoint corresponds to area with >=3 neighbors and distance <100 already checked outside
        if self.mesh is None:
            return False
        try:
            x,y,z = waypoint
            # find area containing waypoint (center itself should be inside)
            # Use area_at with z as eye? For waypoint center, z is floor, so need to add eye_height
            eye = float(getattr(getattr(self.config, 'nav', None), 'eye_height_u', 58.0))
            # For synthetic, waypoint z is floor, so eye_z = floor+eye
            area = self.mesh.area_at(x, y, z+eye)
            if area is None:
                # try without eye offset
                area = self.mesh.area_at(x, y, z)
            if area is None:
                return False
            return len(area.neighbors) >= 3
        except Exception:
            return False

    def step(self, pos, path, now) -> dict:
        """Avanza un tick. Retorna info dict con replan flag, yaw, error, etc."""
        # path can be None, list of waypoints (tuples) or list of area indices
        # Normalize path to list of (x,y,z)
        waypoints: Optional[List[Tuple[float,float,float]]] = None
        if path is None or (hasattr(path, '__len__') and len(path)==0):
            waypoints = None
        else:
            # try to detect if path contains ints (area indices) -> convert via mesh
            if self.mesh is not None and len(path)>0 and isinstance(path[0], int):
                waypoints = []
                for idx in path:
                    try:
                        c = self.mesh.areas[idx].center
                        waypoints.append((c[0], c[1], c[2]))
                    except Exception:
                        pass
            else:
                # assume list of tuples
                waypoints = []
                for p in path:
                    if isinstance(p, (list, tuple)) and len(p)>=3:
                        waypoints.append((float(p[0]), float(p[1]), float(p[2])))
                    elif isinstance(p, dict):
                        waypoints.append((float(p.get('x',0)), float(p.get('y',0)), float(p.get('z',0))))
                    else:
                        # object
                        try:
                            waypoints.append((float(p[0]), float(p[1]), float(p[2])))
                        except Exception:
                            pass
        # store path for idx tracking if new path
        if waypoints is not None:
            # if path changed, reset idx? Simple: if _path is None or waypoints != _path, reset
            if self._path is None or len(waypoints) != len(self._path) or any(a!=b for a,b in zip(waypoints, self._path)):
                self._path = waypoints
                self._idx = 0
            else:
                # keep idx
                pass
        else:
            self._path = None
            self._idx = 0

        x,y,z,yaw = _extract_pos(pos)

        if waypoints is None or self._idx >= len(waypoints):
            # sin goal recovery: girar 90° avanzar 500ms replanificar
            self._ensure_forward(False)
            self._mouse_turn(90.0, now=now, yaw_before=yaw)
            self._ensure_forward(True)
            self._pause(0.5)
            self._ensure_forward(False)
            return {"replan": True, "recovery": True, "yaw": yaw, "error": 0}

        # distance to current waypoint
        # handle advancing if <15u
        # Use 2D distance for waypoint reaching (horizontal)
        cur_wp = waypoints[self._idx]
        dx = cur_wp[0] - x
        dy = cur_wp[1] - y
        dist = math.hypot(dx, dy)
        if dist < 30.0:
            # avanzar
            self._idx += 1
            if self._idx >= len(waypoints):
                # path completed
                self._ensure_forward(False)
                return {"replan": False, "done": True, "yaw": yaw, "error": 0}
            cur_wp = waypoints[self._idx]
            dx = cur_wp[0] - x
            dy = cur_wp[1] - y
            dist = math.hypot(dx, dy)

        # Determine target waypoint for yaw: look-ahead i+1 si |error| <5°
        # First compute yaw to current waypoint
        target_yaw = _yaw_to_target(x, y, cur_wp[0], cur_wp[1])
        error = _normalize_angle(target_yaw - yaw)

        look_ahead_used = False
        target_wp_for_yaw = cur_wp
        if abs(error) < 5.0 and self._idx + 1 < len(waypoints):
            # look-ahead to next
            nxt = waypoints[self._idx + 1]
            target_yaw_la = _yaw_to_target(x, y, nxt[0], nxt[1])
            error_la = _normalize_angle(target_yaw_la - yaw)
            target_yaw = target_yaw_la
            error = error_la
            look_ahead_used = True
            target_wp_for_yaw = nxt
            # keep cur_wp unchanged for intersection check (still current idx)

        # Check intersection condition: nodo ≥3 vecinos <100u
        # If current waypoint is intersection and dist to it <100, do sweep
        # Use original cur_wp (before look-ahead) or current? Spec says "nodo ≥3 vecinos <100u" likely means current target node has >=3 neighbors and we are within 100u of it.
        # So check if waypoint corresponds to intersection and dist <100
        do_sweep = False
        # Need distance to the intersection node (original idx waypoint, not look-ahead)
        # For simplicity, check if any waypoint within 100u has >=3 neighbors
        # We'll check the current idx waypoint's neighbor count and dist
        intersect_dist = math.hypot(waypoints[self._idx][0]-x, waypoints[self._idx][1]-y)
        if intersect_dist < 100.0 and self._is_intersection(waypoints[self._idx]):
            do_sweep = True

        if do_sweep:
            self._ensure_forward(False)
            self._pause(0.2)
            self._pause(0.3)
            self._mouse_turn(60.0, now=now, yaw_before=yaw)
            self._pause(0.3)
            self._mouse_turn(-120.0, now=now, yaw_before=yaw)
            self._pause(0.3)
            self._mouse_turn(60.0, now=now, yaw_before=yaw)
            return {"replan": False, "sweep": True, "yaw": yaw, "error": error, "intersection": True}

        # Normal movement: closed-loop manejo
        # Closed-loop: esperar nueva lectura antes de siguiente corrección
        try:
            if hasattr(self, '_last_turn_t') and self._last_yaw_before is not None:
                # si aún no tenemos nueva lectura (yaw no cambió), esperar
                if abs(_normalize_angle(yaw - self._last_yaw_before)) < 1.0:
                    if now - self._last_turn_t < 0.35:
                        self._ensure_forward(False)
                        return {"replan": False, "turn": True, "yaw": yaw, "error": error, "target_yaw": target_yaw, "waiting": True}
                else:
                    # nueva lectura disponible, actualizar estimación
                    obs = _normalize_angle(yaw - self._last_yaw_before)
                    self._update_cpd_est(obs)
                    self._last_yaw_before = None
        except:
            pass
        if abs(error) > 10.0:
            self._ensure_forward(False)
            self._mouse_turn(error, now=now, yaw_before=yaw)
            return {"replan": False, "turn": True, "yaw": yaw, "error": error, "target_yaw": target_yaw, "look_ahead": look_ahead_used}
        else:
            # mantener W
            self._ensure_forward(True)
            # we have forward held, no turn needed (or small correction already inside >10? but we are <=10, so no turn)
            return {"replan": False, "forward": True, "yaw": yaw, "error": error, "target_yaw": target_yaw, "look_ahead": look_ahead_used}

