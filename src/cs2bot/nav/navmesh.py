"""Parser de navmesh de_dust2.nav según spec byte a byte."""
from __future__ import annotations
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple, Dict, Set, Optional

MAGIC = b"\xCE\xFA\xED\xFE"
VERSION_EXPECT = 0x24  # 36 decimal, byte 0x24
NV_OFFSET = 0x91
VERT_START = 0x95
VERT_END = 0x8DE9
NA_OFFSET_EXPECT = 0x8DE9
AREAS_END = 0x13113

@dataclass
class NavArea:
    index: int
    vertex_indices: List[int]
    vertices: List[Tuple[float, float, float]]
    center: Tuple[float, float, float]
    z: float
    neighbors: Set[int] = field(default_factory=set)

class NavMesh:
    def __init__(self, vertices: List[Tuple[float,float,float]], areas_indices: List[List[int]], eye_height_u: float = 58.0):
        self.vertices = vertices  # global
        self.eye_height_u = float(eye_height_u)
        self.areas: List[NavArea] = []
        # build areas
        for idx, vi in enumerate(areas_indices):
            verts = [vertices[i] for i in vi]
            # center as average
            cx = sum(v[0] for v in verts) / len(verts)
            cy = sum(v[1] for v in verts) / len(verts)
            cz = sum(v[2] for v in verts) / len(verts)
            center = (cx, cy, cz)
            z = cz  # spec .z
            self.areas.append(NavArea(index=idx, vertex_indices=list(vi), vertices=verts, center=center, z=z))
        # build adjacency = arista completa compartida (mismo par de índices de vértice)
        # Definición correcta: dos áreas son vecinas si comparten exactamente los mismos dos vértices consecutivos (orden irrelevant)
        edge_to_areas: Dict[Tuple[int,int], List[int]] = {}
        for area in self.areas:
            n = len(area.vertex_indices)
            for i in range(n):
                a = area.vertex_indices[i]
                b = area.vertex_indices[(i+1) % n]
                key = (a,b) if a < b else (b,a)  # undirected normalized
                edge_to_areas.setdefault(key, []).append(area.index)
        # almacenar para métricas
        self._edge_to_areas: Dict[Tuple[int,int], List[int]] = edge_to_areas
        self._shared_edges: Dict[Tuple[int,int], List[int]] = {k:v for k,v in edge_to_areas.items() if len(v) >= 2}
        # neighbors: comparten arista completa
        for areas_sharing in self._shared_edges.values():
            for i in areas_sharing:
                for j in areas_sharing:
                    if i != j:
                        self.areas[i].neighbors.add(j)
        # cache bbox
        self._bbox_cache = None
        self._components_cache = None

    def bbox(self):
        """Return dict with xmin,xmax,ymin,ymax,zmin,zmax."""
        if not self.vertices:
            return {"xmin":0,"xmax":0,"ymin":0,"ymax":0,"zmin":0,"zmax":0}
        xs = [v[0] for v in self.vertices]
        ys = [v[1] for v in self.vertices]
        zs = [v[2] for v in self.vertices]
        return {"xmin": min(xs), "xmax": max(xs), "ymin": min(ys), "ymax": max(ys), "zmin": min(zs), "zmax": max(zs)}

    def components(self) -> List[List[int]]:
        """Connected components via neighbors (undirected)."""
        if self._components_cache is not None:
            return self._components_cache
        visited = set()
        comps: List[List[int]] = []
        for area in self.areas:
            if area.index in visited:
                continue
            # BFS
            stack = [area.index]
            comp = []
            visited.add(area.index)
            while stack:
                cur = stack.pop()
                comp.append(cur)
                for nb in self.areas[cur].neighbors:
                    if nb not in visited:
                        visited.add(nb)
                        stack.append(nb)
            comps.append(comp)
        # sort by size descending
        comps.sort(key=lambda c: len(c), reverse=True)
        self._components_cache = comps
        return comps

    def edge_count(self) -> int:
        """Aristas compartidas únicas no dirigidas (cada par de vértice que aparece en ≥2 áreas)."""
        try:
            return len(self._shared_edges)
        except AttributeError:
            # fallback recompute
            edges: Set[Tuple[int,int]] = set()
            for area in self.areas:
                n = len(area.vertex_indices)
                for i in range(n):
                    a = area.vertex_indices[i]
                    b = area.vertex_indices[(i+1) % n]
                    key = (a,b) if a < b else (b,a)
                    edges.add(key)
            # but we need shared only: need edge_to_areas
            edge_to_areas: Dict[Tuple[int,int], int] = {}
            for k in edges:
                pass
            # if no cache, compute shared via neighbor logic (approx via counting)
            # simplest: count edges that appear in >=2 areas by scanning
            cnt: Dict[Tuple[int,int], int] = {}
            for area in self.areas:
                n = len(area.vertex_indices)
                for i in range(n):
                    a = area.vertex_indices[i]; b = area.vertex_indices[(i+1)%n]
                    key = (a,b) if a < b else (b,a)
                    cnt[key] = cnt.get(key, 0) + 1
            return sum(1 for v in cnt.values() if v >= 2)

    def directed_edge_count(self) -> int:
        """Aristas compartidas dirigidas (2 por cada no dirigida)."""
        try:
            return len(self._shared_edges) * 2
        except AttributeError:
            return self.edge_count() * 2

    def shared_edge_count(self) -> int:
        """Alias de edge_count para claridad."""
        return self.edge_count()

    def total_edge_count(self) -> int:
        """Total de aristas únicas incluyendo borde (no compartidas)."""
        edges: Set[Tuple[int,int]] = set()
        for area in self.areas:
            n = len(area.vertex_indices)
            for i in range(n):
                a = area.vertex_indices[i]; b = area.vertex_indices[(i+1)%n]
                key = (a,b) if a < b else (b,a)
                edges.add(key)
        return len(edges)

    def neighbor_pair_count(self) -> int:
        """Pares únicos de áreas vecinas (cada par cuenta una vez, aunque compartan >1 arista)."""
        pairs: Set[Tuple[int,int]] = set()
        for area in self.areas:
            for nb in area.neighbors:
                a, b = (area.index, nb) if area.index < nb else (nb, area.index)
                pairs.add((a, b))
        return len(pairs)

    def _point_in_polygon_2d(self, x: float, y: float, poly: List[Tuple[float,float,float]]) -> bool:
        """Ray casting 2D, includes boundary as inside."""
        # poly is list of (x,y,z) vertices in order
        # Use even-odd rule
        inside = False
        n = len(poly)
        # tolerance for point on edge
        for i in range(n):
            x1, y1 = poly[i][0], poly[i][1]
            x2, y2 = poly[(i+1)%n][0], poly[(i+1)%n][1]
            # check point on segment
            # use cross product and within bbox
            # if distance to line < 1e-6 and within segment, consider inside
            # simple check: point equals vertex or on edge
            # We'll compute distance to segment with tolerance 1e-9
            # But for integer coords, exact equality rare; use epsilon
            # Check bounding box
            # Edge case: horizontal edge
            if ((y1 > y) != (y2 > y)):
                xinters = (x2 - x1) * (y - y1) / (y2 - y1 + 1e-30) + x1
                if x <= xinters + 1e-9:
                    inside = not inside
            # Also check if point is exactly on edge (for completeness)
            # Use cross product zero and within segment
            # We treat as inside, but ray casting already handles many cases; if on edge, we want inside
            # So after loop, if not inside but on edge, return True
        if not inside:
            # second pass: check on edge
            for i in range(n):
                x1, y1 = poly[i][0], poly[i][1]
                x2, y2 = poly[(i+1)%n][0], poly[(i+1)%n][1]
                # vector cross
                cross = (x - x1)*(y2 - y1) - (y - y1)*(x2 - x1)
                if abs(cross) < 1e-6:
                    # within segment bounding box
                    if min(x1,x2)-1e-6 <= x <= max(x1,x2)+1e-6 and min(y1,y2)-1e-6 <= y <= max(y1,y2)+1e-6:
                        return True
        return inside

    def area_at(self, x: float, y: float, z_eye: float) -> Optional[NavArea]:
        """Find area containing (x,y) 2D, closest z to z_eye-eye_height_u. Fallback centroid <150u."""
        floor_z_target = z_eye - self.eye_height_u
        candidates: List[tuple[float, NavArea]] = []  # (dz, area)
        for area in self.areas:
            if self._point_in_polygon_2d(x, y, area.vertices):
                dz = abs(area.z - floor_z_target)
                candidates.append((dz, area))
        if candidates:
            # choose smallest dz
            candidates.sort(key=lambda t: t[0])
            return candidates[0][1]
        # fallback: nearest centroid within 150u (2D distance)
        best = None
        best_dist = float('inf')
        for area in self.areas:
            cx, cy, cz = area.center
            dist = ((cx - x)**2 + (cy - y)**2) ** 0.5
            # also consider 3D? spec says centroide <150u, likely 2D euclidean
            if dist < best_dist and dist < 150.0:
                best_dist = dist
                best = area
        return best

    # convenience properties for tests
    @property
    def index(self):
        # for API NavMesh.index? maybe list of indices
        return [a.index for a in self.areas]

    # For compatibility, allow .center/.z/.vertices/.neighbors access via areas[i]

_NAVMESH_CACHE: dict[tuple[str, float, float], NavMesh] = {}

def load_navmesh(path: Path | str, eye_height_u: float = 58.0) -> NavMesh:
    """Load navmesh from .nav file following spec exact. Cache por (ruta,resolved,mtime,eye)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"No existe navmesh: {p}")
    # cache lookup
    try:
        resolved = str(p.resolve())
        mtime = float(p.stat().st_mtime)
        cache_key = (resolved, mtime, float(eye_height_u))
        if cache_key in _NAVMESH_CACHE:
            return _NAVMESH_CACHE[cache_key]
    except Exception:
        cache_key = None
    data = p.read_bytes()
    # magic
    if len(data) < 4 or data[0:4] != MAGIC:
        raise ValueError(f"magic inválido esperado CE FA ED FE got {data[0:4].hex() if len(data)>=4 else 'short'}")
    # version 0x24
    # support both int at 4 and byte at 4
    if len(data) >= 8:
        v32 = int.from_bytes(data[4:8], 'little')
        v_byte = data[4]
        if v32 != VERSION_EXPECT and v_byte != VERSION_EXPECT:
            # still allow but warn? spec says ver 0x24, so enforce
            raise ValueError(f"version inesperada {v32:#x} byte {v_byte:#x} esperado 0x24")
    else:
        if data[4] != VERSION_EXPECT:
            raise ValueError(f"version inesperada {data[4]:#x}")
    # NV
    if len(data) < NV_OFFSET+4:
        raise ValueError("archivo truncado antes de NV")
    NV = int.from_bytes(data[NV_OFFSET:NV_OFFSET+4], 'little')
    # spec says NV=3015 for dust2, but we don't enforce for synthetic tests; we could allow any
    # but for real file we can verify
    # vertices
    vert_start = VERT_START
    # calculate vert_end = vert_start + NV*12, should equal VERT_END for dust2
    expected_vert_end = vert_start + NV * 12
    # For dust2, expected_vert_end == VERT_END (36329). For synthetic, we can't rely on fixed.
    # We'll use expected_vert_end as NA offset, unless it mismatches spec's fixed values for dust2 we verify optionally
    if len(data) < expected_vert_end + 4:
        raise ValueError(f"archivo truncado vertices NV={NV} need {expected_vert_end}")
    vertices: List[Tuple[float,float,float]] = []
    for i in range(NV):
        off = vert_start + i*12
        x = struct.unpack_from('<f', data, off)[0]
        y = struct.unpack_from('<f', data, off+4)[0]
        z = struct.unpack_from('<f', data, off+8)[0]
        vertices.append((x,y,z))
    # NA at expected_vert_end
    na_off = expected_vert_end
    if len(data) < na_off+4:
        raise ValueError("truncado en NA")
    NA = int.from_bytes(data[na_off:na_off+4], 'little')
    # For dust2, NA=2242, na_off should be 0x8DE9
    # Parse areas
    off = na_off + 4
    areas_indices: List[List[int]] = []
    for ai in range(NA):
        if off >= len(data):
            raise ValueError(f"truncado en area {ai}")
        n = data[off]
        off += 1
        if n not in (3,4):
            raise ValueError(f"area {ai} n byte inesperado {n} en offset {off-1}")
        idxs: List[int] = []
        for _ in range(n):
            if off+4 > len(data):
                raise ValueError(f"truncado en indices area {ai}")
            idx = int.from_bytes(data[off:off+4], 'little')
            if not (0 <= idx < NV):
                raise ValueError(f"indice fuera de rango {idx} en area {ai}")
            idxs.append(idx)
            off += 4
        # terminator 0xFFFFFFFF
        if off+4 > len(data):
            raise ValueError(f"truncado en terminador area {ai}")
        term = int.from_bytes(data[off:off+4], 'little')
        if term != 0xFFFFFFFF:
            raise ValueError(f"terminador inesperado {term:#x} en area {ai} off {off}")
        off += 4
        areas_indices.append(idxs)
    # KV3 ignorado: remainder is optional, we don't validate offset == AREAS_END for generic, but for dust2 it should be
    # If this is dust2, verify off == AREAS_END (0x13113)
    # We can check if p.name == "de_dust2.nav" and len indicates dust2 size, then assert
    # But not enforced for synthetic
    mesh = NavMesh(vertices, areas_indices, eye_height_u=eye_height_u)
    # attach debug offsets for testing
    mesh._nv = NV
    mesh._na = NA
    mesh._off_end = off
    # store cache
    try:
        if cache_key is not None:
            _NAVMESH_CACHE[cache_key] = mesh
    except Exception:
        pass
    return mesh

# Helper for synthetic grids
def make_synthetic_grid(nx: int = 5, ny: int = 5, cell: float = 100.0, z: float = 0.0) -> NavMesh:
    """Create 5x5 quads grid for tests. vertices as grid points, areas as quads."""
    vertices: List[Tuple[float,float,float]] = []
    # (nx+1)*(ny+1) vertices
    idx_map: Dict[Tuple[int,int], int] = {}
    for iy in range(ny+1):
        for ix in range(nx+1):
            idx = len(vertices)
            vertices.append((ix*cell, iy*cell, z))
            idx_map[(ix,iy)] = idx
    areas: List[List[int]] = []
    for iy in range(ny):
        for ix in range(nx):
            # quad indices in order: bottom-left, bottom-right, top-right, top-left (counter-clockwise)
            v0 = idx_map[(ix, iy)]
            v1 = idx_map[(ix+1, iy)]
            v2 = idx_map[(ix+1, iy+1)]
            v3 = idx_map[(ix, iy+1)]
            areas.append([v0, v1, v2, v3])
    return NavMesh(vertices, areas, eye_height_u=58.0)

def navmesh_path_for_tests(path: Path) -> Optional[NavMesh]:
    try:
        return load_navmesh(path)
    except FileNotFoundError:
        return None
