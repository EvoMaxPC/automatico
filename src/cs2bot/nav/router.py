"""Router A* sobre navmesh."""
from __future__ import annotations
import heapq
import math
from pathlib import Path
from typing import List, Tuple, Set, Optional, Dict

from .navmesh import NavMesh, load_navmesh

class NavRouter:
    def __init__(self, mesh: NavMesh):
        self.mesh = mesh

    def route(self, start: int, goal: int, blocked_edges: Set[Tuple[int,int]] | None = None) -> Optional[List[int]]:
        """A* con costo 2D centroides, heurística euclidiana a goal, bloqueadas ambos sentidos."""
        if start == goal:
            return [start]
        if start < 0 or start >= len(self.mesh.areas) or goal < 0 or goal >= len(self.mesh.areas):
            return None
        blocked = set()
        if blocked_edges:
            for a,b in blocked_edges:
                blocked.add((a,b))
                blocked.add((b,a))
        # A*
        open_heap: List[Tuple[float, float, int, List[int]]] = []  # (f, g, node, path)
        # heuristic for start
        sx, sy = self.mesh.areas[start].center[0], self.mesh.areas[start].center[1]
        gx, gy = self.mesh.areas[goal].center[0], self.mesh.areas[goal].center[1]
        h0 = math.hypot(sx - gx, sy - gy)
        heapq.heappush(open_heap, (h0, 0.0, start, [start]))
        g_score: Dict[int, float] = {start: 0.0}
        closed: Set[int] = set()
        while open_heap:
            f, g, cur, path = heapq.heappop(open_heap)
            if cur in closed:
                continue
            if cur == goal:
                return path
            closed.add(cur)
            cur_c = self.mesh.areas[cur].center
            for nb in self.mesh.areas[cur].neighbors:
                if (cur, nb) in blocked:
                    continue
                # cost 2D centroides
                nb_c = self.mesh.areas[nb].center
                step = math.hypot(cur_c[0]-nb_c[0], cur_c[1]-nb_c[1])
                ng = g + step
                if nb in g_score and ng >= g_score[nb]:
                    continue
                # if already in closed with better g, skip
                if nb in closed:
                    continue
                g_score[nb] = ng
                h = math.hypot(nb_c[0]-gx, nb_c[1]-gy)
                nf = ng + h
                heapq.heappush(open_heap, (nf, ng, nb, path + [nb]))
        return None

    def navmesh_path_between(self, from_pos: Tuple[float,float,float], to_pos: Tuple[float,float,float], blocked_edges: Set[Tuple[int,int]] | None = None) -> Optional[List[Tuple[float,float,float]]]:
        """Find areas for from/to via area_at, then route, return waypoints as centers."""
        fx, fy, fz = from_pos
        tx, ty, tz = to_pos
        a_from = self.mesh.area_at(fx, fy, fz)
        a_to = self.mesh.area_at(tx, ty, tz)
        if a_from is None or a_to is None:
            return None
        path_idx = self.route(a_from.index, a_to.index, blocked_edges)
        if path_idx is None:
            return None
        # waypoints as centers (x,y,z)
        waypoints: List[Tuple[float,float,float]] = []
        for idx in path_idx:
            c = self.mesh.areas[idx].center
            waypoints.append((c[0], c[1], c[2]))
        return waypoints

def navmesh_path_between(mesh: NavMesh, from_pos: Tuple[float,float,float], to_pos: Tuple[float,float,float], blocked_edges: Set[Tuple[int,int]] | None = None):
    router = NavRouter(mesh)
    return router.navmesh_path_between(from_pos, to_pos, blocked_edges)

def path_length_2d(waypoints: List[Tuple[float,float,float]]) -> float:
    if not waypoints or len(waypoints) < 2:
        return 0.0
    total = 0.0
    for i in range(1, len(waypoints)):
        x1,y1 = waypoints[i-1][0], waypoints[i-1][1]
        x2,y2 = waypoints[i][0], waypoints[i][1]
        total += math.hypot(x2-x1, y2-y1)
    return total
