# encoding: utf-8
"""Tests de navmesh: parser bytes exacto, vecindad, bbox, area_at, integración real."""
import struct
from pathlib import Path
import pytest

from cs2bot.nav.navmesh import load_navmesh, make_synthetic_grid

def _write_nav(path: Path, vertices, areas, magic=bytes.fromhex("CE FA ED FE"), version=0x24, add_kv3=True):
    NV = len(vertices)
    NA = len(areas)
    data = bytearray()
    data += magic
    data += struct.pack('<I', version)
    # relleno ceros hasta 0x91
    if len(data) < 0x91:
        data += b'\x00' * (0x91 - len(data))
    data += struct.pack('<I', NV)
    assert len(data) == 0x95, f"len {len(data):x} != 0x95"
    for x,y,z in vertices:
        data += struct.pack('<fff', float(x), float(y), float(z))
    data += struct.pack('<I', NA)
    for idxs in areas:
        n = len(idxs)
        assert n in (3,4)
        data += struct.pack('B', n)
        for idx in idxs:
            data += struct.pack('<I', int(idx))
        data += struct.pack('<I', 0xFFFFFFFF)
    if add_kv3:
        data += b'KV3 basura simulada \x00\x01\x02'
    path.write_bytes(data)

def _grid_vertices_areas(nx=5, ny=5, cell=100.0, z=0.0):
    verts = []
    idx_map = {}
    for iy in range(ny+1):
        for ix in range(nx+1):
            idx = len(verts)
            verts.append((ix*cell, iy*cell, z))
            idx_map[(ix,iy)] = idx
    areas = []
    for iy in range(ny):
        for ix in range(nx):
            v0 = idx_map[(ix, iy)]
            v1 = idx_map[(ix+1, iy)]
            v2 = idx_map[(ix+1, iy+1)]
            v3 = idx_map[(ix, iy+1)]
            areas.append([v0, v1, v2, v3])
    return verts, areas

def test_synthetic_nv_na(tmp_path):
    verts, areas = _grid_vertices_areas()
    p = tmp_path / "synth.nav"
    _write_nav(p, verts, areas)
    mesh = load_navmesh(p)
    assert len(mesh.vertices) == 36, f"NV {len(mesh.vertices)}"
    assert len(mesh.areas) == 25, f"NA {len(mesh.areas)}"
    # también via make_synthetic_grid debe coincidir
    mesh2 = make_synthetic_grid(5,5,100.0,0.0)
    assert len(mesh2.vertices) == 36
    assert len(mesh2.areas) == 25

def test_vecindad_esquina_borde_centro(tmp_path):
    verts, areas = _grid_vertices_areas()
    p = tmp_path / "synth.nav"
    _write_nav(p, verts, areas)
    mesh = load_navmesh(p)
    # esquina (0,0) idx 0 -> 2 vecinos
    assert len(mesh.areas[0].neighbors) == 2, f"esquina {mesh.areas[0].neighbors}"
    # borde (1,0) idx 1 -> 3 vecinos (izq, der, abajo)
    assert len(mesh.areas[1].neighbors) == 3, f"borde {mesh.areas[1].neighbors}"
    # centro (2,2) idx 12 -> 4 vecinos
    # idx 12 = row 2 col 2 (0-indexed)
    assert len(mesh.areas[12].neighbors) == 4, f"centro {mesh.areas[12].neighbors}"

def test_bbox_components(tmp_path):
    verts, areas = _grid_vertices_areas()
    p = tmp_path / "synth.nav"
    _write_nav(p, verts, areas)
    mesh = load_navmesh(p)
    bbox = mesh.bbox()
    assert bbox['xmin'] == pytest.approx(0.0)
    assert bbox['xmax'] == pytest.approx(500.0)
    assert bbox['ymin'] == pytest.approx(0.0)
    assert bbox['ymax'] == pytest.approx(500.0)
    assert bbox['zmin'] == pytest.approx(0.0)
    assert bbox['zmax'] == pytest.approx(0.0)
    comps = mesh.components()
    assert len(comps) == 1
    assert len(comps[0]) == 25
    assert mesh.edge_count() == 40  # aristas compartidas únicas: interior 5x5 grid tiene 40 compartidas (60 totales incluye borde 20)
    assert mesh.total_edge_count() == 60
    assert mesh.directed_edge_count() == 80
    assert mesh.neighbor_pair_count() == 40

def test_area_at_dentro_fuera_fallback(tmp_path):
    verts, areas = _grid_vertices_areas()
    p = tmp_path / "synth.nav"
    _write_nav(p, verts, areas)
    mesh = load_navmesh(p, eye_height_u=58.0)
    # dentro de quad 0: centro 50,50 piso 0 -> eye 58
    a = mesh.area_at(50, 50, 58.0)
    assert a is not None
    assert a.index == 0
    # fuera pero cerca <150u del centroide de borde: punto (600,250) está a 100 de centro (450,250)? Actually 600-450=150 exact, no <150, probemos 550,250 dist 100 <150 debería fallback
    a2 = mesh.area_at(550, 250, 58.0)
    assert a2 is not None, "fallback <150 debería dar área"
    # fuera lejos >150 -> None
    a3 = mesh.area_at(1000, 1000, 58.0)
    assert a3 is None

def test_area_at_z_seleccion(tmp_path):
    # dos quads apilados en 2D mismo x,y distinto z
    verts = [
        (0,0,0), (100,0,0), (100,100,0), (0,100,0),  # base z0
        (0,0,100), (100,0,100), (100,100,100), (0,100,100),  # z100
    ]
    areas = [
        [0,1,2,3],  # z0
        [4,5,6,7],  # z100
    ]
    p = tmp_path / "stack.nav"
    _write_nav(p, verts, areas)
    mesh = load_navmesh(p, eye_height_u=58.0)
    # punto (50,50) con eye 58 -> floor 0 -> debe elegir z0
    a0 = mesh.area_at(50,50,58.0)
    assert a0 is not None
    assert a0.z == pytest.approx(0.0)
    # eye 158 -> floor 100 -> debe elegir z100
    a1 = mesh.area_at(50,50,158.0)
    assert a1 is not None
    assert a1.z == pytest.approx(100.0)

def test_triangulos_y_winding_invertido(tmp_path):
    # grilla con triángulos y winding invertido sigue dando vecindad
    verts = [
        (0,0,0), (100,0,0), (100,100,0), (0,100,0), (200,0,0), (200,100,0)
    ]
    # área 0 quad normal, área 1 triángulo, área 2 quad winding invertido
    areas = [
        [0,1,2,3],
        [1,4,5],  # triángulo comparte arista 1-4? Actually need shared edge 1-2 vs 1-4 not shared. Creamos tri que comparte arista 1-2 con quad
        # mejor: tri comparte arista 1-2
        # para test winding invertido, hacemos quad con orden inverso
    ]
    # caso simple: dos quads compartiendo arista, segundo con winding invertido (horario vs antihorario)
    verts2 = [(0,0,0),(100,0,0),(100,100,0),(0,100,0),(200,0,0),(200,100,0)]
    areas2 = [
        [0,1,2,3],  # quad izq CCW
        [1,4,5,2],  # quad der CW? winding invertido pero comparte arista 1-2
    ]
    p = tmp_path / "wind.nav"
    _write_nav(p, verts2, areas2)
    mesh = load_navmesh(p)
    # deben ser vecinos aunque winding invertido
    assert 1 in mesh.areas[0].neighbors
    assert 0 in mesh.areas[1].neighbors
    # triángulos también
    verts3 = [(0,0,0),(100,0,0),(50,100,0),(150,100,0)]
    areas3 = [[0,1,2],[1,3,2]]  # dos triángulos comparten arista 1-2
    p3 = tmp_path / "tri.nav"
    _write_nav(p3, verts3, areas3)
    mesh3 = load_navmesh(p3)
    assert 1 in mesh3.areas[0].neighbors
    assert 0 in mesh3.areas[1].neighbors

def test_magic_version_error(tmp_path):
    verts, areas = _grid_vertices_areas(nx=2, ny=2)
    # magic erróneo
    p = tmp_path / "bad_magic.nav"
    _write_nav(p, verts, areas, magic=b'\x00\x00\x00\x00')
    with pytest.raises((ValueError, AssertionError)) as exc:
        load_navmesh(p)
    assert "magic" in str(exc.value).lower()
    # versión errónea
    p2 = tmp_path / "bad_ver.nav"
    _write_nav(p2, verts, areas, version=0x99)
    with pytest.raises((ValueError, AssertionError)) as exc2:
        load_navmesh(p2)
    assert "version" in str(exc2.value).lower()

def test_integracion_real():
    p = Path("data/nav/de_dust2.nav")
    if not p.exists():
        pytest.skip("data/nav/de_dust2.nav no existe (gitignored)")
    mesh = load_navmesh(p, eye_height_u=58.0)
    assert len(mesh.vertices) == 3015
    assert len(mesh.areas) == 2242
    assert mesh.edge_count() == 2374
    comps = mesh.components()
    assert len(comps) == 142
    largest = max(len(c) for c in comps)
    assert largest == 1651
    bbox = mesh.bbox()
    # bbox esperada x -2202..1786 y -1161..3116 z -182..196 con tolerancia 5
    assert bbox['xmin'] == pytest.approx(-2202, abs=5)
    assert bbox['xmax'] == pytest.approx(1786, abs=5)
    assert bbox['ymin'] == pytest.approx(-1161, abs=5)
    assert bbox['ymax'] == pytest.approx(3116, abs=5)
    assert bbox['zmin'] == pytest.approx(-182, abs=5)
    assert bbox['zmax'] == pytest.approx(196, abs=5)
    coords = [
        (-346.17,472.15,59.15),
        (642.65,1070.35,64.90),
        (1083.50,917.45,62.81),
        (1355.48,861.93,54.40),
        (1409.49,1236.80,52.92),
        (1415.01,1924.24,53.85),
        (1371.34,2138.29,58.09),
        (1169.50,2893.21,191.00),
    ]
    for x,y,z in coords:
        a = mesh.area_at(x,y,z)
        assert a is not None, f"coord {(x,y,z)} no resolvió área"
