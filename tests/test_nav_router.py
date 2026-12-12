# encoding: utf-8
"""Tests de router A*."""
import math
import struct
from pathlib import Path
import pytest

from cs2bot.nav.navmesh import load_navmesh, make_synthetic_grid
from cs2bot.nav.router import NavRouter, path_length_2d

def _write_nav(path: Path, vertices, areas):
    NV=len(vertices); NA=len(areas)
    data=bytearray()
    data+=bytes.fromhex("CE FA ED FE")
    data+=struct.pack('<I', 0x24)
    if len(data) < 0x91:
        data+=b'\x00'*(0x91-len(data))
    data+=struct.pack('<I', NV)
    assert len(data)==0x95
    for x,y,z in vertices:
        data+=struct.pack('<fff', float(x),float(y),float(z))
    data+=struct.pack('<I', NA)
    for idxs in areas:
        data+=struct.pack('B', len(idxs))
        for idx in idxs:
            data+=struct.pack('<I', int(idx))
        data+=struct.pack('<I', 0xFFFFFFFF)
    data+=b'KV3'
    path.write_bytes(data)

def _grid_verts_areas(nx=5, ny=5, cell=100.0):
    verts=[]
    m={}
    for iy in range(ny+1):
        for ix in range(nx+1):
            idx=len(verts)
            verts.append((ix*cell, iy*cell, 0.0))
            m[(ix,iy)]=idx
    areas=[]
    for iy in range(ny):
        for ix in range(nx):
            areas.append([m[(ix,iy)], m[(ix+1,iy)], m[(ix+1,iy+1)], m[(ix,iy+1)]])
    return verts, areas

def test_esquina_a_esquina_longitud(tmp_path):
    verts, areas = _grid_verts_areas(5,5,100.0)
    p=tmp_path/"g.nav"
    _write_nav(p, verts, areas)
    mesh=load_navmesh(p)
    router=NavRouter(mesh)
    path=router.route(0, 24, blocked_edges=None)
    assert path is not None
    assert path[0]==0 and path[-1]==24
    # longitud esperada 800 (8 pasos *100)
    length = path_length_2d([mesh.areas[i].center for i in path])
    assert length == pytest.approx(800.0, abs=1.0)
    # camino mínimo no mayor al Manhattan + tolerancia
    # Manhattan en celdas 8*100=800, no puede ser mayor que 900
    assert len(path) == 9  # 8 pasos
    assert length <= 900

def test_arista_bloqueada_desvio(tmp_path):
    verts, areas = _grid_verts_areas(5,5,100.0)
    p=tmp_path/"g.nav"
    _write_nav(p, verts, areas)
    mesh=load_navmesh(p)
    router=NavRouter(mesh)
    orig = router.route(0, 24, None)
    assert orig is not None
    orig_len = path_length_2d([mesh.areas[i].center for i in orig])
    # bloquear arista central 12-13 (centro)
    blocked={(12,13)}
    new = router.route(0,24, blocked_edges=blocked)
    assert new is not None
    # no debe contener la arista bloqueada en ningún orden
    for i in range(len(new)-1):
        assert not ((new[i]==12 and new[i+1]==13) or (new[i]==13 and new[i+1]==12))
    new_len = path_length_2d([mesh.areas[i].center for i in new])
    # desvío más largo o igual (en grilla puede ser igual)
    assert new_len >= orig_len - 1e-6
    # bloqueo en ambos sentidos: probar (13,12) también bloquea
    new2 = router.route(0,24, blocked_edges={(13,12)})
    assert new2 is not None
    for i in range(len(new2)-1):
        assert not ((new2[i]==12 and new2[i+1]==13) or (new2[i]==13 and new2[i+1]==12))

def test_bloquear_todas_salidas_none(tmp_path):
    verts, areas = _grid_verts_areas(3,3,100.0)
    p=tmp_path/"g.nav"
    _write_nav(p, verts, areas)
    mesh=load_navmesh(p)
    router=NavRouter(mesh)
    # bloquear todas las salidas de 0 (vecinos 1 y 3)
    # en 3x3, área 0 vecinos 1 y 3
    blocked={(0,1),(0,3)}
    res = router.route(0, 8, blocked_edges=blocked)
    assert res is None

def test_start_goal_mismo(tmp_path):
    verts, areas = _grid_verts_areas(3,3,100.0)
    p=tmp_path/"g.nav"
    _write_nav(p, verts, areas)
    mesh=load_navmesh(p)
    router=NavRouter(mesh)
    path = router.route(4,4, None)
    assert path == [4]

def test_navmesh_path_between_waypoints(tmp_path):
    verts, areas = _grid_verts_areas(5,5,100.0)
    p=tmp_path/"g.nav"
    _write_nav(p, verts, areas)
    mesh=load_navmesh(p, eye_height_u=58.0)
    router=NavRouter(mesh)
    # from 50,50 eye 58 -> area 0, to 450,450 eye 58 -> area 24
    wps = router.navmesh_path_between((50,50,58.0),(450,450,58.0))
    assert wps is not None
    assert len(wps) >= 2
    # check each waypoint is tuple x,y,z
    for x,y,z in wps:
        assert isinstance(x,float) or isinstance(x,int)
        assert isinstance(y,float) or isinstance(y,int)
    # from == to should give 1 waypoint
    wps2 = router.navmesh_path_between((50,50,58.0),(50,50,58.0))
    assert wps2 is not None
    assert len(wps2) == 1

def test_costo_monotono_no_mayor_manhattan(tmp_path):
    # en grilla, camino no debe ser mayor que Manhattan con desvío razonable
    verts, areas = _grid_verts_areas(4,4,100.0)
    p=tmp_path/"g.nav"
    _write_nav(p, verts, areas)
    mesh=load_navmesh(p)
    router=NavRouter(mesh)
    for s,g in [(0,15),(5,10),(0,3)]:
        path=router.route(s,g,None)
        assert path is not None
        # longitud 2D no debe exceder Manhattan *1.5
        # compute Manhattan in grid units: |dx|+|dy| *100
        # get positions of areas centers
        sc = mesh.areas[s].center
        gc = mesh.areas[g].center
        manhattan = abs(sc[0]-gc[0]) + abs(sc[1]-gc[1])
        length = path_length_2d([mesh.areas[i].center for i in path])
        assert length <= manhattan*1.5 + 1e-6

def test_integracion_real_skip():
    p=Path("data/nav/de_dust2.nav")
    if not p.exists():
        pytest.skip("sin nav real")
    mesh=load_navmesh(p)
    router=NavRouter(mesh)
    # ejemplo del prompt
    wps = router.navmesh_path_between((642.65,1070.35,64.90),(1169.50,2893.21,191.00))
    assert wps is not None
    # longitud positiva
    assert path_length_2d(wps) > 0
    # primeros 5 existen
    assert len(wps) >= 5
