"""Locomotion: control de movimiento via navmesh."""
from __future__ import annotations
import math
import time
from typing import List, Tuple, Optional, Any

from cs2bot.control.controller import MAX_MOUSE_STEP, MAX_MOUSE_STEP_STUCK
from cs2bot.nav.yaw import CPD_REAL_MEASURED, counts_for_yaw_delta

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
        # estimación cpd inicializada aquí para que _mouse_turn no la reinicie
        self._init_estimation()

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
        # estimación online cpd — preserva _last_turn tracking si ya existe
        had_t = getattr(self, '_last_turn_t', None)
        had_counts = getattr(self, '_last_turn_counts', None)
        had_yaw = getattr(self, '_last_yaw_before', None)
        self._cpd_nominal = _get_counts_per_deg(self.config)
        self._cpd_est = self._cpd_nominal
        self._cpd_samples: List[Tuple[float,float]] = []  # (cmd_counts, observed_deg)
        # restaurar tracking para wait-for-new-reading
        if had_t is not None:
            self._last_turn_t = had_t
            self._last_turn_counts = had_counts
            self._last_yaw_before = had_yaw
        else:
            self._last_turn_t: float = 0.0
            self._last_turn_counts: int = 0
            self._last_yaw_before: Optional[float] = None

    def _update_cpd_est(self, observed_deg: float):
        # Estimador online firmado: compara signo de counts mandados vs yaw observado.
        # Si signos opuestos 2 veces seguidas => flip signo cpd + nav_event turn_sign_flip.
        try:
            cmd = float(getattr(self, '_last_turn_counts', 0) or 0)
            if cmd == 0 or observed_deg == 0:
                return
            # signo cmd vs observed: cmd<0 debe producir observed>0 (subir yaw), cmd>0 => observed<0
            # Es decir signo(cmd) == -signo(observed) es correcto.
            # Si signo(cmd) == signo(observed) => signo invertido.
            sign_match_inverted = (cmd * observed_deg) > 0
            if not hasattr(self, '_sign_flip_streak'):
                self._sign_flip_streak = 0
                self._sign_flip_count = 0
            if sign_match_inverted:
                self._sign_flip_streak += 1
            else:
                self._sign_flip_streak = 0
            if self._sign_flip_streak >= 2:
                # flip signo efectivo: cambiar signo de _cpd_est
                try:
                    self._cpd_est = -float(self._cpd_est)
                except: pass
                self._sign_flip_streak = 0
                self._sign_flip_count = getattr(self, '_sign_flip_count', 0) + 1
                # nav_event para diagnóstico
                if not hasattr(self, '_nav_events'):
                    self._nav_events = []
                self._nav_events.append('turn_sign_flip')
                # reset samples
                self._cpd_samples = []
                return
            # actualización magnitud por cpd si signo correcto
            if abs(observed_deg) > 1.0:
                meas_cpd = abs(cmd / observed_deg) if observed_deg else 0
                if 5 < meas_cpd < 100:
                    self._cpd_samples.append((abs(cmd), abs(observed_deg)))
                    if len(self._cpd_samples) > 8:
                        self._cpd_samples = self._cpd_samples[-8:]
                    # mediana robusta
                    cpds = [c/d for c,d in self._cpd_samples if d>0]
                    if cpds:
                        cpds.sort()
                        med = cpds[len(cpds)//2]
                        self._cpd_est = 0.8*float(self._cpd_est) + 0.2*med if self._cpd_est else med
                        # mantener signo positivo si no hubo flip
                        if self._cpd_est < 0:
                            self._cpd_est = abs(self._cpd_est)
                # turn_no_converge: tras 3 intentos |err| no baja 20%
                if not hasattr(self, '_turn_no_converge_streak'):
                    self._turn_no_converge_streak = 0
                    self._turn_no_converge_last_err = None
                    self._turn_burst_count = 0
                self._turn_burst_count += 1
                if self._turn_burst_count >= 3:
                    # si err no mejoró 20%, disparar recovery
                    try:
                        last = float(getattr(self, '_turn_no_converge_last_err', 0) or 0)
                        cur = abs(float(observed_deg) + float(getattr(self,'_last_turn_counts',0))/float(self._cpd_est if self._cpd_est else 36.4)) if False else abs(float(observed_deg))
                        # usar error actual vs último: simplificado guardar histórico
                        if not hasattr(self, '_err_history'):
                            self._err_history = []
                        self._err_history.append(abs(float(observed_deg)))
                        if len(self._err_history) > 3:
                            self._err_history = self._err_history[-3:]
                        if len(self._err_history) == 3:
                            first = self._err_history[0]
                            last_e = self._err_history[-1]
                            if first > 5 and last_e > first*0.8:  # no bajó 20%
                                if not hasattr(self, '_nav_events'):
                                    self._nav_events = []
                                self._nav_events.append('turn_no_converge')
                                self._err_history = []
                                self._turn_burst_count = 0
                    except: pass
        except Exception:
            pass
        return

    def _get_effective_cpd(self) -> float:
        try:
            return float(self._cpd_est)
        except:
            return _get_counts_per_deg(self.config)

    def _mouse_turn(self, deg: float, now: float = 0.0, yaw_before: Optional[float] = None):
        # ÚNICA conversión grados->counts para navegación (signo real: dx = -deg*cpd)
        # Evidencia: dx positivo baja yaw, 2400 counts =>66° =>36.4 cpd
        cpd = self._get_effective_cpd() if hasattr(self, '_cpd_est') else _get_counts_per_deg(self.config)
        counts = counts_for_yaw_delta(deg, cpd)
        if counts == 0:
            return
        # guardar para estimación antes de chunk
        try:
            self._last_turn_t = float(now)
            self._last_turn_counts = int(counts)
            self._last_yaw_before = float(yaw_before) if yaw_before is not None else None
        except:
            pass
        remaining = counts
        # chunk_limit 12*200=2400 counts ≈71°/tick a 33.7 cpd, factor 0.5 =>35°/tick, 150° en 5 ticks <2.5s
        # además, limitar por error restante: si error es 7°, counts será ~236, solo 2 chunks, no 12
        chunk_limit = 12
        # si error es pequeño, chunk_limit efectivo se reduce a lo necesario para ese error
        needed_chunks = (abs(counts) + MAX_MOUSE_STEP - 1)//MAX_MOUSE_STEP if counts else 0
        chunk_limit = min(chunk_limit, needed_chunks)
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
        # si queda remaining grande (ej 6000 counts para 180°), se completará en próximos ticks tras nueva lectura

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

        # Normal movement: closed-loop - esperar nueva lectura antes de siguiente ráfaga
        # Limita por error restante y evita pasarse con cpd ~33.7 (12 chunks*200=2400≈71°/tick)
        try:
            if hasattr(self, '_last_turn_t') and self._last_yaw_before is not None:
                if abs(_normalize_angle(yaw - self._last_yaw_before)) < 1.0:
                    # solo esperar si tiempo avanzó (evita bloquear tests con now=0 repetido)
                    if now - self._last_turn_t < 0.35 and now > self._last_turn_t + 1e-9:
                        self._ensure_forward(False)
                        return {"replan": False, "turn": True, "yaw": yaw, "error": error, "target_yaw": target_yaw, "look_ahead": look_ahead_used, "waiting": True}
                else:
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

