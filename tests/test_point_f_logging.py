"""Punto 7: log.jsonl con campos, resumen y diagnostico."""
import json, pathlib
from cs2bot.sim.patrol_sim import run_simulation

def test_f_log_campos(tmp_path, focus_check=lambda:True):
    out=tmp_path/"f_log"
    r=run_simulation(seed=0, seconds=20, output_dir=out)
    lp=out/"log.jsonl"
    assert lp.exists()
    lines=lp.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines)>0
    for i,line in enumerate(lines[:5]):
        e=json.loads(line)
        assert "stuck_reason" in e
        assert "turn_deg_commanded" in e
        assert "turn_deg_measured" in e
        assert "yaw_est" in e
        assert "explore_target_yaw" in e
        # pos solo si hay GSI position -> no debe estar o None en modo sin pos
        # pero campos existen
        # check encoding utf-8 handled
    # resumen
    rp=out/"resumen.txt"
    assert rp.exists()
    txt=rp.read_text(encoding="utf-8")
    assert "atascos por motivo" in txt.lower() or "atascos" in txt.lower()
    assert "giro medio comandado" in txt.lower()
    assert "giro medio medido" in txt.lower()
    assert "tiempo máximo trabado" in txt.lower()
    # diagnostico
    dp=out/"diagnostico.txt"
    assert dp.exists()
    dtxt=dp.read_text(encoding="utf-8")
    # debe contener OK o ALERTA
    assert "ALERTA" in dtxt or "OK" in dtxt

def test_f_diagnostico_alerta_giro(tmp_path, focus_check=lambda:True):
    # crear log artificial con giro <60
    out=tmp_path/"f_alert"
    out.mkdir(parents=True, exist_ok=True)
    lp=out/"log.jsonl"
    # escribir 1 entrada con giro 30
    e={"t":0,"state":"STUCK_MANEUVER","turn_deg_commanded":30,"turn_deg_measured":30, "yaw_est":0, "explore_target_yaw":0, "stuck_reason":"motion"}
    lp.write_text(json.dumps(e)+"\n", encoding="utf-8")
    # resumen fake
    from cs2bot.diagnostics import generate_diagnostics
    from cs2bot.config import load_config
    cfg=load_config()
    txt=generate_diagnostics(out, cfg, summary={"state_durations":{"STUCK_MANEUVER":[6.0]}, "state_time":{"STUCK_MANEUVER":6}, "stuck_total":1, "fps":30})
    assert "ALERTA" in txt
    # también verificar que archivo tiene ALERTA
    dtxt=(out/"diagnostico.txt").read_text(encoding="utf-8")
    assert "ALERTA" in dtxt

def test_f_no_pos_solo_sim():
    # en modo sin posición, la métrica cobertura solo simulador; en juego se loguea yaw_est no celdas
    # verificar que config default no tiene gsi_position
    from cs2bot.config import load_config
    cfg=load_config()
    assert cfg.agent.gsi_position_enabled is False
    # simulador sí calcula cobertura
    r=run_simulation(seed=0, seconds=10)
    assert r['coverage_pct']>0
