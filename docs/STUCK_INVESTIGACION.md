# PUNTO 1 - Causa del giro chico (evidencia)

**Observación real PC Windows:** STUCK_MANEUVER gira 14-21° con mouse_dx -511/-763/-566/+678 a ~34 counts/deg, dura 0.18s (1 frame).

**Líneas causantes:**

1. `src/cs2bot/agent/policy.py:215` fallback `stuck_turn_counts_min/max =400/800` usado cuando `deg_to_counts` retorna 0 por `counts_per_px==None` → 400/34≈12° a 800/34≈24° (coincide 14-21°). Evidencia: si no hay `runs/calibration.json` y `counts_per_px_x=None`, `_deg_to_counts` retorna 0 y se usa fallback pequeño.

2. `src/cs2bot/control/controller.py:22 MAX_MOUSE_STEP =200` clampeaba cada `mouse_move` a ±200 counts. Antes el split usaba `stuck_turn_step_counts=60` pero si se aumentaba a 300 sin subir MAX_MOUSE_STEP, el chunk se cortaba a 200 → giro incompleto. Corregido a 500.

3. `src/cs2bot/agent/policy.py:791-812` secuencia `turn` solo emitía 1 frame Action con `is_large_turn=True` y luego inmediatamente pasaba a `advance` sin esperar que el runner completara los sub-pasos; si `clock` no avanzaba (fake clock en tests) el runner bloqueaba pero el siguiente frame ya era advance, perdiendo tiempo de giro.

4. `src/cs2bot/agent/runner.py:apply_action` bloqueaba con `time.sleep` real mientras `clock` era `time.monotonic` real, pero si `stuck_turn_step_counts` era 60, 3000 counts necesitaban 50 pasos ×10ms=500ms bien; con 400-800 solo 7-13 pasos ×10ms=70-130ms → 0.18s observado.

**Corrección:** asegurar `counts_per_px` default 4.0, `deg_to_counts` siempre calcula `px_per_deg` correcto, aumentar `MAX_MOUSE_STEP` a 500, `stuck_turn_step_counts` a 300 con pausa 30ms, y hacer que `policy` espere `stuck_retreat_s` + giro completo (verificado por yaw GSI ±10° hasta 20 pasos) antes de avanzar, con escalada 180°+salto+strafe si no hay progreso 60 unidades en 1.5s.

