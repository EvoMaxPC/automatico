"""Nav policy: selección de goal con heat, visita, distancia y bloqueo runtime."""
from __future__ import annotations
import math
import random
from pathlib import Path
from typing import Dict, List, Set, Tuple, Optional

from .navmesh import NavMesh
from .router import NavRouter

class NavGoalPolicy:
    """Selecciona goal entre alcanzables."""
    def __init__(self, mesh: NavMesh, router: Optional[NavRouter] = None, config=None, rng: Optional[random.Random]=None):
        self.mesh = mesh
        self.router = router or NavRouter(mesh)
        self.config = config
        self.rng = rng or random.Random(0)
        self.heat: Dict[int, int] = {}  # area idx -> count
        self.visited: List[int] = []  # goals visited order
        self.blocked_edges: Set[Tuple[int,int]] = set()
        self.replans: int = 0
        self.max_without_goal: float = 0.0
        self._without_goal_since: Optional[float] = None
        self._last_goal_time: Optional[float] = None
        self._heading_samples: List[float] = []
        # stuck detection
        self._stuck_since: Optional[float] = None
        self._last_edge: Optional[Tuple[int,int]] = None
        self._last_area: Optional[int] = None
        self._last_pos: Optional[Tuple[float,float,float]] = None

    def _reachable_from(self, current: int) -> List[int]:
        # Use components: all in same component
        comps = self.mesh.components()
        for comp in comps:
            if current in comp:
                return comp
        # fallback BFS via router? Use all areas where route exists
        reachable = []
        for area in self.mesh.areas:
            if area.index == current:
                continue
            # check route exists (same component check already does)
            # we already have component, so just use it
            pass
        return reachable

    def select_goal(self, current_area: int) -> int:
        reachable = self._reachable_from(current_area)
        if not reachable:
            return current_area
        # filter out current
        candidates = [c for c in reachable if c != current_area]
        if not candidates:
            return current_area
        # scoring
        cur_c = self.mesh.areas[current_area].center
        best = None
        best_score = -1e9
        scores: Dict[int,float] = {}
        for cand in candidates:
            cc = self.mesh.areas[cand].center
            dist = math.hypot(cur_c[0]-cc[0], cur_c[1]-cc[1])
            score = 0.0
            heat = self.heat.get(cand, 0)
            score += heat * 10.0
            if 800 <= dist <= 2500:
                score += 50.0
            elif dist < 800:
                # small penalty for close, but not too much
                score -= (800 - dist) * 0.01
            else:
                score -= (dist - 2500) * 0.005
            if cand in self.visited[-6:]:
                score -= 1000.0
            scores[cand] = score
            if score > best_score:
                best_score = score
                best = cand
        # if best is penalized (in last 6) try fallback most distant not visited
        if best is not None and best in self.visited[-6:]:
            not_visited = [c for c in candidates if c not in self.visited]
            if not_visited:
                # most distant
                def d(c):
                    cc = self.mesh.areas[c].center
                    return math.hypot(cur_c[0]-cc[0], cur_c[1]-cc[1])
                best = max(not_visited, key=d)
            else:
                # all visited, fallback to most distant overall not to repeat too soon? Pick most distant
                def d2(c):
                    cc = self.mesh.areas[c].center
                    return math.hypot(cur_c[0]-cc[0], cur_c[1]-cc[1])
                # sort by distance descending and pick first not in last 6 if possible, else most distant
                sorted_cands = sorted(candidates, key=d2, reverse=True)
                for cand in sorted_cands:
                    if cand not in self.visited[-6:]:
                        best = cand
                        break
                else:
                    best = sorted_cands[0]
        if best is None:
            # fallback most distant not visited
            cur_c = self.mesh.areas[current_area].center
            def d(c):
                cc = self.mesh.areas[c].center
                return math.hypot(cur_c[0]-cc[0], cur_c[1]-cc[1])
            not_visited = [c for c in candidates if c not in self.visited]
            if not_visited:
                best = max(not_visited, key=d)
            else:
                best = max(candidates, key=d)
        # never None
        if best is None:
            best = candidates[0]
        self.visited.append(best)
        if len(self.visited) > 200:
            self.visited = self.visited[-200:]
        # reset without goal timer
        self._without_goal_since = None
        self._last_goal_time = None
        return best

    def observe(self, current_area: Optional[int], detections, state: str, now: float):
        """Actualizar heat y tracking. Llamar cada tick. state ENGAGE guarda heat."""
        if state == "ENGAGE" and detections:
            # detections is list of detections, or count
            cnt = len(detections) if hasattr(detections, '__len__') else int(detections)
            if cnt > 0 and current_area is not None:
                self.heat[current_area] = self.heat.get(current_area, 0) + cnt
        # heading sample
        if current_area is not None:
            # y sample heading? We'll store yaw if available via mesh? For now not
            pass
        # without goal tracking: if state PATROL and no goal? We consider when select_goal not called for a while
        # For max_without_goal, we need to know when we have no goal (path None). We'll manage externally.

    def on_area_change(self, new_area: int, now: float):
        if self._last_area is not None and new_area != self._last_area:
            # record edge crossed
            self._last_edge = (self._last_area, new_area)
        self._last_area = new_area

    def check_stuck(self, w_pressed: bool, vel: float, now: float) -> Optional[Tuple[int,int]]:
        """Si W apretado y vel<20 durante 1.0s, retorna arista a bloquear y resetea. Si no, None."""
        if w_pressed and vel < 20.0:
            if self._stuck_since is None:
                self._stuck_since = now
            elif (now - self._stuck_since) >= 1.0:
                # stuck confirmed
                edge = self._last_edge
                # reset
                self._stuck_since = None
                if edge is not None:
                    # mark blocked both directions
                    a,b = edge
                    self.blocked_edges.add((a,b))
                    self.blocked_edges.add((b,a))
                    self.replans += 1
                    return edge
                else:
                    # no edge to block, still count replan?
                    self.replans += 1
                    return None
        else:
            self._stuck_since = None
        return None

    def reset_blocked(self):
        self.blocked_edges.clear()
        self.replans = 0

    def summary(self):
        visited_unique = len(set(self.visited))
        blocked = len(self.blocked_edges)//2  # undirected count (each stored both directions)
        # replans already
        # max_without_goal: we track max time without goal (not implemented fully, return stored)
        # heading mean: average of heading samples (if any)
        heading_mean = sum(self._heading_samples)/len(self._heading_samples) if self._heading_samples else 0.0
        return {
            "nodos_visitados": len(self.visited),
            "nodos_visitados_unicos": visited_unique,
            "aristas_bloqueadas": blocked,
            "replans": self.replans,
            "max_sin_goal": self.max_without_goal,
            "heading_medio": heading_mean,
            "heat": dict(self.heat),
        }

    def record_heading(self, yaw: float):
        self._heading_samples.append(float(yaw))
        if len(self._heading_samples) > 1000:
            self._heading_samples = self._heading_samples[-1000:]

# Helper for runner integration
def create_nav_policy(mesh: NavMesh, config=None):
    return NavGoalPolicy(mesh, config=config)

