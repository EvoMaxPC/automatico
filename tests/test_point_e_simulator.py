"""Punto 6: simulador 2D offline tests a-e."""
import pathlib, json, random
from cs2bot.sim.patrol_sim import run_simulation
from cs2bot.config import load_config

def test_e_a_nunca_trabado_mas_4s(tmp_path, focus_check=lambda:True):
    r=run_simulation(seed=0, seconds=120)
    assert r['max_stuck'] <4.0, f"max_stuck {r['max_stuck']} >4s"
    # also check log entries never have continuous STUCK >4s
    # compute max continuous from log
    max_cont=0
    cur=0
    for e in r['log_entries']:
        if e['state']=="STUCK_MANEUVER":
            cur+=0.05
            max_cont=max(max_cont, cur)
        else:
            cur=0
    assert max_cont <4.0

def test_e_b_cubre_60_en_120s(tmp_path, focus_check=lambda:True):
    r=run_simulation(seed=0, seconds=120)
    assert r['coverage_pct'] >=60, f"coverage {r['coverage_pct']} <60"
    assert r['visited'] >= int(0.6*r['reachable'])

def test_e_c_giros_90_180(tmp_path, focus_check=lambda:True):
    r=run_simulation(seed=0, seconds=120)
    assert len(r['turn_commanded'])>0, "debe haber giros destrabe"
    for c in r['turn_commanded']:
        assert 90 <= abs(c) <=180, f"giro {c} fuera 90-180"
    for m in r['turn_measured']:
        # medido con ruido ±10% => 81-198 aprox, pero debe estar cerca 90-180 ±15
        assert 60 <= abs(m) <=210, f"medido {m} fuera rango"

def test_e_d_mismo_seed_mismo_resultado(tmp_path, focus_check=lambda:True):
    r1=run_simulation(seed=42, seconds=30)
    r2=run_simulation(seed=42, seconds=30)
    assert r1['coverage_pct']==r2['coverage_pct']
    assert r1['atascos']==r2['atascos']
    assert r1['max_stuck']==r2['max_stuck']
    assert r1['turn_commanded']==r2['turn_commanded']

def test_e_e_sale_pared_menos_6s_90pct(tmp_path, focus_check=lambda:True):
    # reuse patrol_sim wall escape logic simplified: max_stuck <6 for 90% seeds
    ok=0
    for s in range(50):
        r=run_simulation(seed=s, seconds=30)
        # if max_stuck >6 then fail wall escape (approx)
        if r['max_stuck'] <6:
            ok+=1
    assert ok >=45, f"solo {ok}/50 salieron en <6s, requiere 90%"

def test_e_comando_sim_patrol(tmp_path, focus_check=lambda:True):
    out=tmp_path/"sim_out"
    r=run_simulation(seed=0, seconds=20, output_dir=out)
    assert (out/"log.jsonl").exists()
    assert (out/"resumen.txt").exists()
    assert (out/"diagnostico.txt").exists()
    txt=(out/"resumen.txt").read_text(encoding="utf-8")
    assert "cobertura" in txt.lower()
    assert "atascos" in txt.lower()
