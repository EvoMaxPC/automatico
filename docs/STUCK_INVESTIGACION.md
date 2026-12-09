# PUNTO B - Causa raíz del giro chico (evidencia con líneas)

**Observación real PC Windows:** `STUCK_MANEUVER` gira 14-21° (`mouse_dx` -511/-763/-566/+678 a ~33.7 counts/deg, 0.18 s, 1 frame).

## De dónde lee Policy el valor
1. `src/cs2bot/config.py:AgentConfig.counts_per_px_x/y` (default `None`, validado `ge=0`).
2. `config/config.yaml:agent.counts_per_px_x/y = 4.0` (valor real usado).
3. `src/cs2bot/agent/calibration.py:resolve_counts_per_px()` prioriza `cfg.agent.counts_per_px_x` si no es `None`; si es `None` intenta `runs/calibration.json`.
4. `src/cs2bot/agent/runner.py:89-103` resuelve `cpx,cpy = resolve_counts_per_px(cfg.agent)` y crea `effective_cfg = cfg.agent.model_copy(update={counts_per_px_x:cpx, ...})` que se pasa a `Policy(effective_cfg, ...)`.
5. `src/cs2bot/agent/policy.py:_deg_to_counts` lee `self.cfg.counts_per_px_x` y `fov_h_deg`/`capture_width` y llama `src/cs2bot/agent/aim.py:deg_to_counts`.

Formulas:
```
f_px = (capture_width/2)/tan(rad(fov/2))  # 1280,106° => 482 px
px_per_deg = f_px * π/180                  # 8.42 px/°
counts_per_deg = counts_per_px * px_per_deg # 4.0*8.42 =33.7 c/°
counts = deg * counts_per_deg              # 90°=>3033, 180°=>6066
```

## Por qué podía llegar None en la corrida real
- `AgentConfig` default `None` (sin `load_config` → `None`).
- Si `Policy` se instancia con `AgentConfig()` directo (tests / instanciación previa) o `runs/calibration.json` faltante y `config.yaml` no cargado (por ejemplo al crear `Policy` en un script sin `load_config`), `counts_per_px_x` queda `None`.
- `aim.deg_to_counts()` antes retornaba `0` silencioso si `counts_per_px is None` (`src/cs2bot/agent/aim.py:68`).
- `policy._deg_to_counts` también tenía `except: return deg*10` grueso.
- `policy._start_stuck_maneuver:226` detectaba `counts==0` y caía al fallback `patrol.stuck_turn_counts_min/max 400/800` → 400/33.7≈11.9° a 800/33.7≈23.7°, coincide 14-21° observado.
- Segundo clamp: `controller.MAX_MOUSE_STEP=200` cortaba `stuck_turn_step_counts=60` o `300` a 200 → giro incompleto en un chunk.

## Corrección (líneas)
- `src/cs2bot/agent/aim.py:68-69` ahora `raise ValueError` si `counts_per_px is None` (error claro, no 0 silencioso).
- `src/cs2bot/agent/policy.py:169-176` ahora `raise RuntimeError` si `cpx is None` con mensaje que pide `config.yaml` 4.0.
- `src/cs2bot/agent/policy.py:225-230` eliminado fallback silencioso 400/800; si `counts==0` ahora `raise`.
- `src/cs2bot/config.py` y `config/config.yaml` mantienen `counts_per_px_x/y=4.0`; `runner.py` siempre inyecta `effective_cfg` con ese valor.
- `controller.py` distingue `MAX_MOUSE_STEP` vs `MAX_MOUSE_STEP_STUCK` con `allow_large`.

## Tabla final (punto B)

| Parámetro | Valor final | Por qué |
|-----------|-------------|---------|
| `MAX_MOUSE_STEP` | 200 | Límite seguridad para aim normal (evita saltos Anti-Cheat, `controller.py:22`) |
| `MAX_MOUSE_STEP_STUCK` | 300 | = `stuck_turn_step_counts`; permite chunk completo de destrabe sin fragmentar de más; usado solo con `allow_large=True` en `runner._do_axis` (`controller.py:24`) |
| `stuck_turn_step_counts` | 300 | 90°→10 pasos, 180°→20 pasos; máx 20 pasos dentro de límite; antes 60 era insuficiente (50 pasos para 180°), 300 equilibra tiempo 10*30ms=0.3s-20*30ms=0.6s |
| `stuck_turn_step_delay_ms` | 30 | Delay medido entre sub-pasos; sin depender FPS: `counts = grados*counts_per_deg`; total maniobra <2.5s `stuck_maneuver_max_s` |

Verificación: con `config.yaml` real (4.0,1280,106°): `90°→3033 counts ±5%` (2881-3185) y `180°→6066 counts ±5%` (5763-6369), ejecutados completos en pasos de ≤300.
