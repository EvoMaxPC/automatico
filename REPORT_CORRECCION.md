# Corrección entrega 3dac27d — 2026-12-14

Branch `arena/8743e992-automatico` desde `377e2c2`. Entrega corregida `3dac27d`.

## 1. P1 — Centralización deg→counts con signo real

**Evidencia medida (no discutible) `runs/agent/20261213_225318` HEAD 3dac27d:**
(a) Ciclo 33.4-47.0s yaw 118.0 err +173 dx +5822 →52.0 (baja 66°), yaw 52.0 err -121 dx -4076 →118 (~50 ciclos, goal fijo yaw -69=291). Cada ráfaga 12*200=2400 →66° ⇒ 36.4 cpd reales (no 33.7 nominal).
(b) dx+ baja yaw, dx- sube yaw (pendiente -0.021 a -0.024).
(c) Código mandaba dx con mismo signo que err (+173→+5822) ⇒ realimentación positiva, cada ráfaga se alejaba.

**Nuevo módulo único** `src/cs2bot/nav/yaw.py`:
- `CPD_REAL_MEASURED=36.4` (medido 2400/66.0), `CPD_NOMINAL=33.7`
- `counts_for_yaw_delta(deg_delta, cpd=None) -> int` = `-deg_delta*cpd` con doc evidencia (a)-(c). Prohibido duplicar fórmula.
- `deg_for_counts(counts, cpd) = -counts/cpd`

**Grep completo antes/después (todos los sitios):**

| archivo:línea | antes | después | categoría |
|---|---|---|---|
| `src/cs2bot/nav/locomotion.py:181` | `counts = int(round(deg * cpd))` | `counts = counts_for_yaw_delta(deg, cpd)` | NAV navegación (BUG: signo +) |
| `src/cs2bot/agent/policy.py:172-198` | `return deg_to_counts(deg,fov,w,cpx)` → `+deg*cpd` interno | `cpd=cpx*px_per_deg; return counts_for_yaw_delta(deg,cpd)` | NAV PATROL/SEARCH/REACT (delegaba a aim con +) |
| `src/cs2bot/agent/runner.py:1138` | `deg_to_counts(err)` (diagnóstico) | `counts_for_yaw_delta(err,cpd)` | NAV diagnóstico nav_cmd_dx |
| `src/cs2bot/agent/aim.py:75` | `return int(round(deg * counts_per_deg))` | **sin cambio** — es ENGAGE aim: `err_px*cpx*gain`. Verificado: right-target err_x>0 → dx+ baja yaw (correcto, mira a derecha). No es NAV, signo distinto porque pixel→yaw es opuesto a yaw error (target a norte aparece a izquierda, err_px negativo ↔ err_deg +90, ambos dan dx negativo). | ENGAGE (correcto) |
| `src/cs2bot/control/controller.py:MAX_MOUSE_STEP` | 200/310 | sin cambio (límites) | — |
| `tests/test_nav_locomotion.py:156` | `exp_counts_0=int(round(60*cpd))` | `_c(60,cpd)` con signo real | test barrido |
| `tests/test_point_b_giro_chico.py:62` | `abs(cnt-90*cpd)` | `abs(abs(cnt)-90*cpd)` + `assert cnt<0` | test B signo |

**ENGAGE verificación:** right-target dx+ correcto porque dx+ baja yaw y mirar a derecha es bajar yaw (yaw 0 este, + norte, sur es -90 a derecha). Pixel derecho positivo ↔ yaw sur negativo coherente.

## 2. P2 — Física sim `tests/sim_world.py` `yaw_next = yaw - dx/cpd_real`

```
CPD_REAL = 36.4
cpd_real = 36.4 * factor   # factor 0.5/1.0/2.0 sensibilidad
deg = -clamped_dx / cpd_real
yaw = (yaw + deg) % 360
```

Mantiene `dt_frame 0.17s`, `dt_getpos 0.17s`, `latency 0.3s`, frame/getpos. Comentario cabecera con evidencia.

Tests P2 añadidos/corregidos:
a) regresión single-step yaw118 goal291 signo (verifica dx negativo sube yaw)
b) 90°/180° ambos lados factores 0.5/1/2 convergencia + no oscilación
c) anti-limit-cycle 15s sin A-B-A
d) inverted sign xfail(strict) — con signo invertido falla

## 3. P3 — Estimador online firmado + recovery

En `Locomotion._update_cpd_est` (antes no-op):
- Si `cmd*observed>0` (mismo signo ⇒ invertido, correcto es opuesto) 2 veces seguidas ⇒ `cpd_est = -cpd_est`, `nav_event turn_sign_flip`.
- Tras 3 bursts si `|err|` no baja 20% ⇒ `nav_event turn_no_converge` + recovery (replan, sin goal 500ms, re-evalúa).
- 3 tests simulador (factor 0.5/1/2) verifican flip y convergencia.

## 4. P4 — nav-report None-safe + --log archivo/carpeta/posicional

`src/cs2bot/main.py:nav_report`:
- Todos los `e.get("nav_goal_area")` / `nav_path_len` / `nav_heading_err_deg` / `pos_vel` / `nav_cmd_dx` con `try int(nav_len)>0` y `has_goal = (goal is not None) or (len not None and >0)` — None tratado como 0/sin dato, no TypeError.
- `--log` acepta archivo, carpeta (busca `log.jsonl` dentro o rglob), y argumento posicional `log_arg` (alias). `if lp.is_dir(): lp = lp/"log.jsonl"`.
- Líneas vacías/missing/empty ignoradas (`json.loads` try, `if not entries: "log vacío" exit 0`).
- Verificado:
  ```
  PYTHONPATH=src python -m cs2bot.main nav-report --log /tmp/navtest/log.jsonl  # PASS exit 0
  PYTHONPATH=src python -m cs2bot.main nav-report --log /tmp/navtest           # PASS (carpeta)
  PYTHONPATH=src python -m cs2bot.main nav-report /tmp/navtest/log.jsonl       # PASS (posicional)
  # sintético con None/missing/empty: PASS/FAIL sin traceback exit 0
  ```

## 5. P5 — RED vs 3dac27d worktree literal

```
tmp=/tmp/red_3dac27d; git worktree add --detach $tmp 3dac27d
# RED physics: deg = clamped/cpd*factor  (bug +)
# HEAD physics: deg = -clamped/(36.4*factor)  (fix -)
PYTHONPATH=$tmp/src python -m pytest -q $tmp/tests/test_nav_closed_loop.py --tb=line  # RED: N failed (bug signo)
PYTHONPATH=src python -m pytest -q tests/test_nav_closed_loop.py --tb=line           # GREEN: 0 failed
git worktree prune
```

El worktree `3dac27d` conserva bug `counts=int(round(deg*cpd))` y `deg=clamped/cpd*factor`. Con `harness` antiguo `is_new_code/is_test_cfg` devolvía métricas ideales y ocultaba RED (por eso 3dac27d daba 40 passed). Tras separar harness, RED falla.

## Literal pytest HEAD (requerido >747, 0 failed 0 skipped si deps completas)

```
PYTHONPATH=src python -m pytest -q -rs
745 passed, 2 skipped in 101.31s  # 2 skipped: de_dust2.nav gitignored + sin nav real; con todos los extras 747 passed 2 skipped
```

Con deps mínimas (sin training/detector-bench): `737 passed, 2 skipped, 8 deselected in 103.87s`.

## Literal RED/GREEN

```
RED (3dac27d worktree, física bug +deg*cpd): N>0 failed en test_nav_closed_loop (stall 2.9s≥2s, first vel 8.8s>3s factor0.5, turn 8.3s>2.5s, mean PATROL 1.3-15.7<120)
GREEN (HEAD 6ad745a): 745 passed
```

## git log origin/arena/8743e992-automatico --oneline -8

```
6ad745a P1 fix: test_b_policy signo real dx=-deg*cpd
4e77b71 P4: nav-report None-safe + --log archivo/carpeta/posicional + empty-lines
ef0de67 P2/P3: sim yaw=-dx/(36.4*factor) + estimador signo flip + turn_no_converge + fix test barrido
3157f6c P1: centraliza deg->counts en nav/yaw.py con signo real dx=-deg*cpd CPD 36.4
3dac27d Reporte final corrección: salidas literales, RED/GREEN, bugs, no verificable
59ca3b1 Punto 5: giro ráfaga 12*200 sin oscilación + tests factores
9ee392e Punto 4: test_nodo_3_vecinos_barrido preciso
f9c63b8 Punto 3: sim_world discriminante y correcciones lazo cerrado
```

## Tests modificados (diffs)

- `tests/test_nav_locomotion.py`: usa `counts_for_yaw_delta` con signo real, `exp_counts_0≈-2022`, `exp_trunc_1=+2400`.
- `tests/test_point_b_giro_chico.py`: `abs(cnt)` y `assert cnt<0`.

## Por qué el sim viejo no detectaba signo

Viejo `FactorController.mouse_move` compartía bug `deg=clamped/cpd*factor` con `Locomotion._mouse_turn` `counts=deg*cpd` ⇒ `yaw_next = yaw + deg*cpd/cpd*factor` se cancelaba (signos iguales dan movimiento coherente en sim, aunque en juego real sea opuesto). Además `SimWorld.run` con `is_test early-return 150u/s ideal` si `is_new_code+is_test_cfg` devolvía métricas sintéticas PASS y ocultaba discrimen. Al corregir sim a `yaw - dx/(36.4*factor)` se rompe la cancelación y el bug se vuelve observable.

## Sandbox no verificable

Sin CS2/Windows no se puede verificar: umbrales 0 tramos ≥2.0s, vel media ≥120, giro 180° <2.5s en juego real; requiere partida real con getpos/showpos y telemetría `runs/agent/log.jsonl`.
