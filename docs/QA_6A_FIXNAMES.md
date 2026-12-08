# QA — PROMPT 6A-FIXNAMES: dataset-prepare pierde imágenes por nombres repetidos

Branch `arena/8743e992-automatico` 200e2d7 → 29803d5

## Bug
data/frames 3 sesiones 33,68,291 imgs todas frame_000001.jpg... → train 312+val80=392 informados pero en disco 211+80=291. Causa: `out/images/{train,val}/frame_000001.jpg` colisionan, `shutil.copy2` sobrescribe silencioso.

## Fix
### `prepare.py`
- `_dest_stem(img,src)` prefix `<sesion>_<stem>` usando `relative_to(src)` join partes con `_`. Ej `20261207_235407_frame_000001.jpg` y `.txt` mismo stem.
- Colisión: antes de copiar se verifica global `seen[stem]` → `ValueError Colisión de nombres de destino`; en `copy_set` también verifica `dest_img.exists()` → `FileExistsError` no sobrescribe.
- Verificación post-escritura: cuenta `glob(*)` en `images/train`, `labels/train`, `images/val`, `labels/val` y compara con `len(train_images)` etc.; verifica `train_stems != val_stems` solapamiento y `imgs==lbls` stems; si no coincide `RuntimeError`.
- `--force`: solo si `out/dataset.yaml` existe, borra solo `images/`, `labels/`, `dataset.yaml` dentro de `--out` via `shutil.rmtree`; si no existe dataset.yaml → `FileExistsError` rechaza. Nunca borra fuera de out (assert_not_steamapps).
- `_compute_split_boxes` para `dry-run` y resumen real: cajas por clase por split y `dedup_removed`.
- Retorna `train_on_disk`, `val_on_disk`, `train_labels_on_disk`, `val_labels_on_disk`, `train_boxes_per_class`, `val_boxes_per_class`.

### `main.py`
- `dataset-prepare --help` ya tenía `--force`/`--classes`, se mantiene.
- `dry-run` muestra: `train: X val: Y`, `train cajas: ct/t o player`, `val cajas:`, `duplicadas eliminadas`.
- Real muestra: `train: X val: Y`, `dataset.yaml:`, `duplicadas:`, `en disco train: X img/Y lbl`, `en disco val:`, `verificación: train/val sin solapamiento ✓`, `train cajas:`, `val cajas:`.

## Tests
- `test_dataset.py` actualizado: `reject_out_not_empty` ahora verifica que `--force` sin dataset.yaml rechaza, y con dataset.yaml previo borra viejos.
- `test_dataset_single.py` actualizado: verificar prefijo `sess_` y contenido por inclusión no por nombre exacto.
- `test_dataset_fixnames.py` 8 tests:
  1. `tres_sesiones_nombres_identicos_preservadas` → total disco == revisado, informado==disco, ningún nombre en ambos splits, imagen==etiqueta stems.
  2. `suma_disco_igual_revisado_single` → single también preserva.
  3. `imagen_etiqueta_contenido_coincide` → contenido txt coincide origen.
  4. `force_regenera_sin_dejar_viejos` → viejo.jpg borrado, extra.txt fuera de images/labels preservado.
  5. `colision_falla` → src/a/b + src/a_b colisionan a `a_b_frame_000001` → ValueError.
  6. `force_rechaza_sin_dataset_yaml` → FileExistsError dataset.yaml.
  7. `dry_run_muestra_conteos_y_cajas` → train_boxes_per_class, val, dedup, no crea dataset.yaml.
  8. `verificacion_post_escritura_train_val_no_solapan` → train_on_disk==train etc.

Result: `pytest -q` 251 passed, 2 skipped. `tests/test_dataset*` 23 passed.

## --help
```
Usage: dataset-prepare [OPTIONS]
 --src <path> * , --out <path> * , --val-fraction [0.0-1.0] [0.2], --block-size [1..] [20], --seed [0], --dry-run, --force, --classes two/single [two]
```

## Ejemplo real
```
[dry-run] revisadas=10 train=5 val=5 bloques=2
 train cajas ct=5 t=0 dedup=0
 val cajas ct=5 t=0
REAL: train=5 val=5 en disco train 5 lbl 5 val 5 lbl 5
```

## No verificado en sandbox
- CS2 real no instalado, sin GSI/captura monitor completo.
- `yolov8n.pt` descarga Internet no ejecutada.
- Windows `steamapps` path solo vía `assert_not_steamapps` mock.

