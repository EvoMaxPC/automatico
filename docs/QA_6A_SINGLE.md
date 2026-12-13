# QA — PROMPT 6A-SINGLE: Opción de una sola clase en dataset-prepare

**Branch:** `arena/8743e992-automatico` (base `377e2c2` main) — no se creó rama nueva.
**Commits chicos:** 516ea44 (6A-NAV previo) → 200e2d7 (6A-SINGLE)
**Fecha:** 2026-12-07 — Sandbox Linux, prueba real CS2 / captura GSI no verificable en sandbox.

---

## 1) Requerimiento

Deathmatch bots todos enemigos indistinguibles → `dataset-prepare` debe soportar modo unificado.

| # | Tarea | Aceptación |
|---|-------|------------|
| 1 | `dataset-prepare --classes [two\|single]` default `two` | `two` comportamiento actual intacto; `single` toda caja pasa a clase `0` y `dataset.yaml names:{0:player}` nc=1; `.txt` originales en `data/frames` intactos |
| 2 | Dedup IoU>0.9 tras unir | Si dos cajas quedan casi idénticas al unificar, eliminar duplicada y mostrar en resumen |
| 3 | `dataset-stats --classes single` | Mostrar total unificado `player` además de desglose |
| 4 | `detector-train/eval/predict/bench` no hardcodeen `ct/t` | Leer nombres de modelo/yaml, corregir para 1 o 2 clases |
| 5 | Tests | single unifica, two no cambia, yaml 1 clase, originales intactos, dedup IoU |

---

## 2) Cambios implementados

### `src/cs2bot/dataset/prepare.py`
- Nuevas funciones `_iou_box(a,b)` y `_deduplicate_boxes(boxes, iou_thresh=0.9)` — IoU en coordenadas normalizadas cx,cy,w,h → x1,y1,x2,y2; elimina duplicado si IoU>0.9.
- `prepare_dataset(..., classes="two"|"single")` con validación `ValueError` si valor inválido.
- `copy_set()`: en `single` lee `lp.read_text()`, `parse_label_text()`, unifica a `Box(cls=0, cx,cy,w,h)`, deduplica, escribe con `serialize_boxes(filtered)` solo en `out/labels/{train,val}`. En `two` mantiene `shutil.copy2` (copia exacta). No toca originales.
- `dataset.yaml`: `single` → `names={0:"player"} nc=1`, `two` → `names={0:"ct",1:"t"} nc=2` desde `CLASS_NAMES`.
- Retorna `dedup_removed` y `classes` en dict.

### `src/cs2bot/dataset/stats.py`
- `dataset_stats(src, classes="two"|"single")` — si `classes=="single"` añade `info["player_total"]=sum(boxes_per_class.values())`.

### `src/cs2bot/main.py`
- `dataset-stats`: nuevo `typer.Option("--classes", default="two")` con validación y `Exit(2)` si inválido; pasa `classes` a `stats_fn`; imprime `player (unificado): N` cuando single.
- `dataset-prepare`: nuevo `--classes` con validación, pasa a `prepare_dataset(..., classes=classes)`.
- Resumen: `typer.echo(f"  duplicadas eliminadas (IoU>0.9): {result['dedup_removed']}")` si >0.
- `detector-predict/bench`: `COLORS = {0:(255,0,0),1:(0,128,255)}` verificado — funciona para 1 clase (solo usa 0) y 2 clases. No se generalizó a N colores arbitrarios para no agregar funcionalidad nueva innecesaria (especifica: commits chicos, no nueva feature).

### `src/cs2bot/vision/detector.py`
- Nuevo `_resolve_name(cls_id, names)` — soporta `dict` (claves int o str), `list/tuple`, fallback `CLASS_NAMES`.
- `yolo_results_to_detections(results, names=None)` y `parse_boxes_to_detections(boxes, names=None)` — infieren `effective_names` de `results[0].names` si `names is None`; reemplaza hardcode `CLASS_NAMES[c]` por `_resolve_name(c, effective_names)`.
- `UltralyticsBackend.predict`: lee `model.names` (o de `results`) y pasa a `yolo_results_to_detections(results, names=names)` — ya no asume 2 clases.

### `src/cs2bot/vision/training.py`
- `preflight_dataset`: valida `names` contra `["ct","t"]` o `["player"]` (soporta dict ordenado o lista).

**Diff 516ea44..200e2d7:** 6 archivos, 318 inserciones, 25 borrados.

```
src/cs2bot/dataset/prepare.py | 84 +++++++++++++++++++
src/cs2bot/dataset/stats.py   |  5 +-
src/cs2bot/main.py            | 19 ++++-
src/cs2bot/vision/detector.py | 54 +++++++++++-
src/cs2bot/vision/training.py | 16 ++--
tests/test_dataset_single.py  |165 +++++++++++++++++
```

---

## 3) Hallazgos detector-* (tarea 4)

| Comando | Antes | Después | Verificación |
|---------|-------|---------|--------------|
| `detector-train` `preflight_dataset` | `if set(names)!=set(CLASS_NAMES)` → solo 2 clases | Acepta `["ct","t"]` o `["player"]` (dict o lista) | Manual + test |
| `UltralyticsBackend.predict` | `yolo_results_to_detections(results)` hardcode `CLASS_NAMES[c]` | Lee `model.names`/`result.names` → `_resolve_name` | Código |
| `yolo_results_to_detections` | `Detection(name=CLASS_NAMES[c])` | `_resolve_name(c, effective_names)` con fallback | Test `test_detector_names_resolved_single` |
| `detector-predict/bench` `COLORS` | `{0:(255,0,0),1:(0,128,255)}` | Mantenido — válido para nc=1 (usa 0) y nc=2 (usa 0,1); no hay hardcode de nombres, solo colores | Revisión main.py:1855,1965 |
| `detector-eval` | Lee yaml `names` para métricas | Ya leía yaml, compatible con single | Revisión |

**Conclusión:** Ningún `detector-*` hardcodea `ct/t` tras fix. Colores quedan intencionalmente fijos (rojo/azul) — para single se usa un color, para two dos colores, sin romper.

---

## 4) Tests (tarea 5)

Archivo nuevo `tests/test_dataset_single.py` — 7 tests:

1. `test_single_unifies_to_class_zero` — source mixto ct/t (6 imgs), `prepare(..., classes="single")` → todos los `.txt` destino `cls==0`.
2. `test_two_no_cambia` — mismo source, `classes="two"` → destino `==` origen exacto, `dedup_removed==0`.
3. `test_yaml_single_one_class` — `single` → `nc==1 names[0]==player len==1`; `two` → `nc==2 names[0]==ct names[1]==t`.
4. `test_originales_intactos_single` — compara `read_text` antes/después en `src/sess/*.txt` → iguales.
5. `test_dedup_iou_single` — `frame_000000.txt` con `0 0.5 0.5 0.2 0.2` + `1 0.5 0.5 0.2 0.2` (mismo bbox clases distintas) → `dedup_removed==1`, destino 1 caja cls 0.
6. `test_dataset_stats_single_player_total` — `dataset_stats(..., classes="single")["player_total"] == sum(boxes_per_class)` == `total_boxes` two.
7. `test_detector_names_resolved_single` — FakeResult con `names={0:"player"}` → `yolo_results_to_detections` resuelve `name=="player"`.

Resultado:

```
tests/test_dataset_single.py 7 passed
tests/test_dataset.py         8 passed (existentes no rotos)

Total suite: pytest -q → 243 passed, 2 skipped in 23.04s
```

---

## 5) Salida `dataset-prepare --help` (criterio)

```
Usage: main.py dataset-prepare [OPTIONS]

 Prepara dataset YOLO con split por bloques.

╭─ Options ───────────────────────────────────────────────╮
│ *  --src            <path>   Carpeta raíz con imágenes.│
│ *  --out            <path>   Carpeta de salida dataset.│
│    --val-fraction   <float>  Fracción val. [default: 0.2]│
│    --block-size     <int>    Tamaño de bloque. [default: 20]│
│    --seed           <int>    Seed split determinista. [default: 0]│
│    --dry-run        <bool>   Solo mostrar, no escribir.│
│    --force          <bool>   Sobrescribir si existe.   │
│    --classes        <str>    Modo clases: two (ct/t) o single (player). [default: two]│
│    --help           <bool>   Show message and exit.    │
╰─────────────────────────────────────────────────────────╯

Usage: main.py dataset-stats [OPTIONS]
│ *  --src      <path>  Carpeta raíz con imágenes (recursivo).│
│    --classes  <str>   Modo clases: two (ct/t) o single (player). [default: two]│
```

---

## 6) No verificado en sandbox

- Captura pantalla completa/monitor: `launch options` `-insecure -novid -console -condebug -windowed -noborder` sin `-w/-h` correcto — no verificado en sandbox Linux (no hay CS2 instalado, no hay `steamapps` real).
- GSI real y `detector-train` con pesos `yolov8n.pt` (descarga Internet) no ejecutados — se mockeó en tests.
- Ventana GUI `run_label_gui` con `waitKeyEx` sobre Windows con CS2 no testeable headless — se verificó vía `test_label_nav.py` 7 passed con mocks.

**Regla:** Nunca se escribe en `steamapps`, solo GSI/captura/inputs simulados — `assert_not_steamapps` presente en `prepare.py` y `training.py`.

---

## 7) Cómo probar manual

```bash
# two (default) — debe ser idéntico al comportamiento previo
python -m cs2bot.main dataset-prepare --src data/frames --out /tmp/ds_two --block-size 20 --seed 0 --force --classes two
cat /tmp/ds_two/dataset.yaml  # nc:2 names {0:ct,1:t}
diff data/frames/20240101_120000/frame_000000.txt /tmp/ds_two/labels/train/frame_000000.txt  # igual

# single — unifica y dedup
python -m cs2bot.main dataset-prepare --src data/frames --out /tmp/ds_single --block-size 20 --seed 0 --force --classes single
cat /tmp/ds_single/dataset.yaml  # nc:1 names {0:player}
grep -v "^0 " /tmp/ds_single/labels/train/*.txt  # debe estar vacío (todas clase 0)

# stats
python -m cs2bot.main dataset-stats --src data/frames --classes two
python -m cs2bot.main dataset-stats --src data/frames --classes single  # línea extra player (unificado)
```

