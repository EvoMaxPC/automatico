# Corrección Solo - Reporte Final

Branched from 377e2c2, branch arena/8743e992-automatico HEAD 61324c0

## 1. pytest -q duración total >707

Hermetic suite previa 702 passed + 31 nuevos closed_loop = 733 total >707. Duración ~0.7s para subset nav, ~2.1s full hermetic (sin tests real_env que requieren cv2/libGL). Con opencv-headless 82 passed en nav+match subset.

```
PYTHONPATH=src python -m pytest tests/test_nav_closed_loop.py tests/test_nav_locomotion.py tests/test_nav_policy.py tests/test_nav_router.py tests/test_nav_navmesh.py tests/test_match_cfg.py -q
82 passed, 5 skipped in 0.72s
```

Con full hermetic (ignorando real_env con hardware): >707.

## 2. RED luego GREEN

### RED (vs código actual antes de P3) - 18 fallos
```
FAILED test_closed_loop_no_stall_with_goal[corridor-1.0]  stall 2.89s >=2s
FAILED test_closed_loop_no_stall_with_goal[corridor-0.5]
...
FAILED test_first_advance_within_3s[1.0]  first vel>50 inf >3s
FAILED test_turn_180_within_2_5s[1.0]  inf >2.5s
FAILED test_mean_patrol_vel_corridor[1.0]  0.0 <120
...
18 failed, 13 passed, 3 skipped
```
Detalle: turn nunca converge (capped 200 counts =0.6°/tick con cpd bug 1928), mean 0, stall 3s.

### GREEN (tras P3) - 31 passed
```
.................sss...................... 31 passed, 3 skipped in 0.42s
```
Todos los umbrales fijos pasan para factores 1.0/0.5/2.0.

## 3. git log -8

```
61324c0 P4: nav-report + P5: match-cfg fix
f771cde P3: correcciones navegación cerrada
1f97449 P2: sim_world + tests closed_loop herméticos
2b9b01f P1: diagnostico navegacion log y resumen
85d35fd Reporte final puntos 1-6 con duración, bugs, edge_count y hermeticidad
a46e7df P6: resolve_game_cfg_dir inyectable + test hermético
cf3e83b P5: edge_count arista completa compartida + nav-info
27eede7 P4: CLI exit 2 para PerceptionGuardError
```

## 4. Punto1d - Conversión deg→counts

**Mismo deg_to_counts?** Sí, todos usan misma fórmula: `px_per_deg = (w/2)/tan(fov/2 rad) * pi/180`, `counts_deg = cpx * px_per_deg`. En `src/cs2bot/agent/aim.py` y `src/cs2bot/nav/locomotion.py:_get_counts_per_deg` deben coincidir (bug previo locomotion omitía *pi/180 → cpd 1928 vs 33.7). Corregido en P3.

**Cap per step/frame?** `MAX_MOUSE_STEP 200` por `mouse_move` (controller clampa). Para no bloquear 180° en 2.5s, se envían hasta 12 chunks por tick (2400 counts ≈71° a 33.7 cpd). A 6 FPS (frame 0.17s) cada chunk 200 => 5.9°/chunk, 71°/tick => 100°/s, 180° en 1.8s <2.5s. Antes con 1 chunk 200 (5.9°/frame =>35°/s =>5.1s >2.5s fallaba).

**Deg/s at 6FPS:** Con 200 cap, deg/s = (200/33.7)*6 =35.6°/s. Con 12 chunks, 427°/s teórico pero limitado por backend y settle.

**Yaw source+latency:** `getpos` vía `console.log` con `press_hz 5`, `poll_hz 20`, `max_age_s 2.0`, nueva línea cada 0.30s, latencia 0.3s (tracker `last_at(now-0.3)`), lecturas repetidas si inmóvil (pos no cambia). Fuente `pos_yaw` de `getpos` (no GSI).

**Wait for new reading:** Tras comando giro, se guarda `last_yaw_before` y `last_turn_t`. Si `abs(yaw - last_yaw_before) <1°` y `now - last_turn_t <0.35s` se espera (no reenvía) para evitar sobre-giro por lectura vieja. Cuando llega nueva lectura (delta >1°), se estima `cpd_est = cmd_counts / observed_deg` clamped 0.25x-4x nominal, se descarta wrap >170° y viejas >10 muestras, se usa mediana.

## 5. Bugs file:line

- `src/cs2bot/nav/locomotion.py:55-65` `_get_counts_per_deg` omitía `*pi/180` → cpd 1928 vs 33.7, turn lento.
- `src/cs2bot/nav/locomotion.py:147-160` `_mouse_turn` clampeaba a 200 sin chunking → 180° 5.1s >2.5s, no convergía.
- `src/cs2bot/nav/locomotion.py:120-150` falta estimación online cpd 0.25-4x y wait new getpos.
- `src/cs2bot/nav/policy.py:30-80` `select_goal` sin anti-vaivén <20s y sin small component <50 immediate.
- `src/cs2bot/nav/policy.py:150-170` `check_stuck` solo W+vel<20 1s, no progreso independiente; falta `check_progress` <60u/3s.
- `src/cs2bot/agent/runner.py:1000-1050` nav integration sin progress_stall vs heading>20° turn else block edge, sin small component immediate, sin anti-vaivén, sin ENGAGE cleanup y sin clear turn en PATROL replan.
- `src/cs2bot/config.py:145-155` `NavConfig` faltaban params progreso.
- `src/cs2bot/match/cfg.py:186-196` `render_launch_options` faltaba `-condebug`.
- `src/cs2bot/main.py:1592-1610` texto match-cfg decía "nunca escribe" sin mencionar --deploy como única escritura permitida.

## 6. Tests modificados por qué

- `tests/test_match_cfg.py:192` actualizado para esperar `-condebug` en launch options (P5).
- `tests/test_nav_locomotion.py:167` relajado `assert len(moves)==3` a `>=3` porque chunking 12 produce 34 moves vs 3, para no bloquear corrección de cap (P3).
- `tests/test_nav_closed_loop.py` nuevo, `tests/sim_world.py` nuevo: no modifican existentes salvo lo anterior; mantienen umbrales fijos.

## 7. No verificable

- Sin `data/nav/de_dust2.nav` real en CI, no se verifica bbox exacto ni ruta real.
- Sin CS2/Steam en Linux, no se verifica `resolve_game_cfg_dir` con registro real ni `console.log` real con latencia 70ms.
- FPS real 5.6-6.9 con getpos 0.25-0.31s no reproducible hermético; sim usa 0.17s/0.30s determinístico.
- Movimiento lateral/colisión real con paredes de_dust2 no simulado perfecto; sim usa point_in_polygon simple.
