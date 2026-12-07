# cs2bot — experimento de agente que juega CS2 contra bots

Proyecto de **investigación** en Python para desarrollar un agente que juega
Counter-Strike 2 de forma automática **solo contra bots**, en un servidor
local **offline**, con el juego lanzado con `-insecure` (sin VAC).

El agente percibe el juego únicamente mediante **Game State Integration (GSI,
oficial)** y **captura de pantalla**, y actúa con **inputs simulados** de
teclado y ratón. Hoy el proyecto incluye la configuración, los chequeos de
seguridad, el receptor de GSI, el grabador de estados (`gsi.jsonl`), la
captura pasiva de pantalla, el controlador de teclado/mouse seguro con
tecla de emergencia y el generador de configuración de partida contra bots
(`cs2bot_pre.cfg`/`cs2bot_match.cfg`); la lógica del agente todavía no está
implementada.

## Reglas de seguridad (estrictas)

Estas reglas son parte del proyecto y **no son negociables**:

1. **Prohibido** leer memoria del proceso del juego.
2. **Prohibido** inyectar DLLs.
3. **Prohibido** modificar archivos del juego.
4. **Prohibido** usar el agente en matchmaking, Premier o servidores
   comunitarios.
5. Solo se permite: **GSI**, **captura de pantalla** e **inputs simulados**
   de teclado y ratón.
6. El juego debe ejecutarse **siempre** con `-insecure` (VAC desactivado) en
   un **servidor local offline** contra bots.

`cs2bot check` y `cs2bot run` verifican automáticamente que CS2 esté
corriendo con `-insecure` antes de continuar. Si CS2 corre sin ese flag, el
agente se niega a arrancar.

## Estructura del repositorio

```
.
├── README.md
├── requirements.txt
├── pyproject.toml            # paquete cs2bot, Python >=3.11
├── .gitignore
├── config/
│   └── config.yaml
├── src/cs2bot/
│   ├── __init__.py
│   ├── config.py             # carga y valida config.yaml con pydantic
│   ├── safety.py             # chequeos de seguridad y guarda steamapps
│   ├── logging_setup.py      # logging a consola y a logs/app.log
│   ├── main.py               # CLI con typer (collect/label/dataset)
│   ├── gsi/
│   │   ├── __init__.py
│   │   ├── models.py         # modelos pydantic tolerantes del payload GSI
│   │   ├── cfg.py            # genera gamestate_integration_cs2bot.cfg
│   │   ├── server.py         # receptor HTTP local (solo stdlib)
│   │   └── recorder.py       # graba estados a runs/<fecha>/gsi.jsonl
│   ├── capture/
│   │   ├── __init__.py
│   │   ├── fps.py            # FPSMeter y FrameLimiter
│   │   ├── screen.py         # captura pasiva con mss
│   │   └── stream.py         # generador iter_frames
│   ├── control/
│   │   ├── __init__.py
│   │   ├── errors.py         # InputError, EmergencyStopError, WindowNotFocusedError
│   │   ├── keys.py           # SCANCODES, VK_CODES, resolve_*
│   │   ├── backend.py        # InputBackend, WindowsInputBackend, FakeBackend
│   │   ├── emergency.py      # EmergencyStop por polling global
│   │   └── controller.py     # Controller seguro, MAX_MOUSE_STEP, build_controller
│   ├── match/
│   │   ├── __init__.py
│   │   ├── settings.py       # MatchSettings y PRESETS (dm/comp/duel)
│   │   └── cfg.py            # render_pre/match_cfg, write_match_cfgs, launch_options
│   ├── vision/
│   │   ├── __init__.py
│   │   └── classes.py        # CLASS_NAMES=("ct","t") cls0 CT cls1 T
│   ├── labeling/
│   │   ├── __init__.py
│   │   ├── yolo_format.py    # Box cls/cx/cy/w/h, box_from/to_pixels, parse/serialize/validate
│   │   ├── session.py        # LabelSession min_size 8, add_box/undo/clear/set_class
│   │   ├── store.py          # list_images/label_path/is_reviewed/load/save atómica/progress
│   │   └── gui.py            # run_label_gui OpenCV (ct azul, t naranja)
│   ├── collect/
│   │   ├── __init__.py       # frame_difference gris 64x36 0..1
│   │   └── collector.py      # _extract_gsi_info/_should_save_gsi/collect_loop
│   └── dataset/
│       ├── __init__.py
│       ├── stats.py          # scan_dataset, dataset_stats recursivo + warnings
│       └── prepare.py        # prepare_dataset bloques seed val no vacío + dataset.yaml
├── tests/
│   ├── fixtures/
│   │   └── gsi_sample.json   # payload realista de GSI de CS2
│   ├── test_safety.py
│   ├── test_gsi_models.py
│   ├── test_gsi_cfg.py
│   ├── test_gsi_server.py
│   ├── test_gsi_recorder.py
│   ├── test_fps.py
│   ├── test_capture_screen.py
│   ├── test_capture_stream.py
│   ├── test_control_keys.py
│   ├── test_control_backend.py
│   ├── test_control_emergency.py
│   ├── test_control_controller.py
│   ├── test_match_settings.py
│   ├── test_match_cfg.py
│   ├── test_vision_classes.py
│   ├── test_yolo_format.py
│   ├── test_labeling_session_store.py
│   ├── test_collect.py
│   ├── test_dataset.py
│   └── test_cli_help.py
└── scripts/
    └── .gitkeep
```

## Instalación

Requiere **Python 3.11 o superior**.

```bash
python -m venv .venv

# Linux / macOS
source .venv/bin/activate
# Windows (PowerShell)
# .venv\Scripts\Activate.ps1

pip install -e .
```

Para correr los tests:

```bash
pip install pytest
pytest
```

## Configuración

La configuración vive en `config/config.yaml`:

| Sección      | Clave          | Valor por defecto      |
|--------------|----------------|------------------------|
| `game`       | `process_name` | `cs2.exe`              |
| `game`       | `window_title` | `Counter-Strike 2`     |
| `gsi`        | `host`         | `127.0.0.1`            |
| `gsi`        | `port`         | `3000`                 |
| `gsi`        | `auth_token`   | token local de ejemplo |
| `capture`    | `monitor`      | `1`                    |
| `capture`    | `width`        | `1280`                 |
| `capture`    | `height`       | `720`                  |
| `capture`    | `target_fps`   | `30`                   |
| `input`      | `emergency_key`| `f10`                  |
| `experiment` | `output_dir`   | `runs`                 |

El archivo se valida con pydantic al arrancar; si falta una sección o un
valor no es válido, la CLI termina con un error claro.

## Lanzar CS2 con `-insecure`

1. Abrí Steam y asegurate de que Counter-Strike 2 esté instalado.
2. Cerrá CS2 si está abierto.
3. Abrí las propiedades del juego en Steam y, en **Opciones de lanzamiento**,
   agregá `-insecure`. Alternativamente, lanzalo desde una terminal
   (Windows):

   ```powershell
   "C:\Program Files (x86)\Steam\steamapps\common\Counter-Strike Global Offensive\game\bin\win64\cs2.exe" -insecure
   ```

   En Linux, con el mismo criterio:

   ```bash
   ~/.steam/steam/steamapps/common/"Counter-Strike Global Offensive"/game/bin/linuxsteamrt64/cs2 -insecure
   ```

4. Creá una partida **local offline** contra bots. No entrar nunca a
   matchmaking, Premier ni servidores comunitarios con el agente activo.

> `-insecure` desactiva VAC para esa sesión. Aun así, usá el agente solo en
> un servidor local offline.

## Uso de la CLI

```bash
python -m cs2bot.main check
```

Ejemplo de salida con CS2 cerrado:

```
cs2bot v0.1.0
Python: 3.11.2
CS2 corriendo (cs2.exe): no
Flag -insecure: no
Configuración: .../config/config.yaml
Salida del experimento: runs
Aviso: CS2 no está corriendo; iniciá el juego con -insecure antes de usar 'run'.
```

- `check`: valida la configuración, ejecuta `assert_safe_environment()` e
  imprime un resumen (CS2 corriendo sí/no, flag `-insecure` sí/no, versión de
  Python).
- `run`: por ahora solo ejecuta los chequeos de seguridad e imprime
  «Aún no implementado». Se niega a continuar si la seguridad falla.

Ambos comandos aceptan `--config/-c` para indicar otro archivo YAML:

```bash
python -m cs2bot.main check --config config/config.yaml
```

El log se escribe en consola y en `logs/app.log`.

## GSI (Game State Integration)

La percepción del juego usa **GSI**, el mecanismo **oficial** de Valve para
exponer el estado de la partida. Se mantienen intactas las reglas del inicio:
solo GSI, captura de pantalla e inputs simulados; nunca memoria del proceso,
DLLs ni modificaciones del juego.

### Generar el archivo de integración

```bash
python -m cs2bot.main gsi-cfg
```

Genera `gamestate_integration_cs2bot.cfg` en `runs/`
(o en la carpeta que indiques con `--out-dir`):

```bash
python -m cs2bot.main gsi-cfg --out-dir mi_carpeta
```

El archivo usa el URI `http://{gsi.host}:{gsi.port}` y el token
`gsi.auth_token` de `config/config.yaml`, con `timeout` 5 s, `buffer` y
`throttle` de 0.1 s, `heartbeat` 10 s, y las secciones `provider`, `map`,
`round`, `player_id`, `player_state`, `player_weapons` y
`player_match_stats`.

> **Importante:** cs2bot **nunca escribe dentro de la carpeta del juego**.
> Genera el `.cfg` en el proyecto y **vos lo copiás manualmente**. Como
> protección adicional, el comando se niega a escribir en cualquier ruta que
> contenga `steamapps`.

### Copiar el archivo (manual)

Copiá `gamestate_integration_cs2bot.cfg` a:

```
<Steam>/steamapps/common/Counter-Strike Global Offensive/game/csgo/cfg/
```

En CS2 la carpeta sigue llamándose `csgo`. Después **reiniciá CS2**: el
archivo se lee únicamente al iniciar el juego. Verificá que el token del
`.cfg` coincida con `gsi.auth_token` de la configuración.

### Probar con `gsi-listen`

Con CS2 abierto (con `-insecure`) en una partida local contra bots:

```bash
python -m cs2bot.main gsi-listen
```

Imprime una línea resumida por cada estado recibido:

```
[de_dust2] ronda 3 | CT 2-1 T | HP 100 | armor 50 | arma ak47 30/90 | kills 2 deaths 0
```

- Termina con **Ctrl+C** o con `--seconds N`.
- Guarda los estados en `runs/<YYYYmmdd_HHMMSS>/gsi.jsonl` (una línea JSON por
  estado; **sin** el token de auth). Usá `--no-record` para desactivarlo.
- Primero ejecuta los chequeos de seguridad: si CS2 corre **sin**
  `-insecure`, se niega a continuar. Si CS2 está cerrado, solo avisa y queda a
  la espera (útil para probar el receptor).
- Si pasan 15 segundos sin recibir estados, muestra un aviso para revisar el
  `.cfg`, el token y que CS2 esté en partida.

```bash
python -m cs2bot.main gsi-listen --seconds 30
python -m cs2bot.main gsi-listen --no-record
```

## Captura de pantalla

La captura es **pasiva**: solo se lee la imagen del monitor con `mss`
(`ScreenCapture.grab()`), sin leer memoria del juego ni inyectar nada.
Se mantiene en `capture.screen` y se expone en la CLI.

### Medir rendimiento con `capture-bench`

```bash
python -m cs2bot.main capture-bench --seconds 10
# guardar el último frame para verificar encuadre
python -m cs2bot.main capture-bench --seconds 5 --save-last /tmp/ultimo.png
```

El comando pasa primero por `assert_safe_environment()` (se niega si CS2
corre sin `-insecure`). Captura a `capture.target_fps` durante N segundos,
imprime el FPS en vivo **una vez por segundo** y al final muestra:

- frames totales, tiempo total y **FPS promedio**
- **FPS ventana min/max** (muestras por segundo, ventana 60)
- **tiempo medio de `grab()` en ms** y **p95 en ms**
- tamaño del monitor y tamaño de salida (`capture.width` x `height`)

Apuntá a **>= 30 FPS a 1280x720** (lo que usa el modelo por defecto).
Si el FPS es bajo, bajá la resolución del juego o cerrá aplicaciones que
compitan por GPU.

> **Recomendación:** ejecutá CS2 en **modo ventana sin bordes (borderless)**
> o en ventana a la resolución del monitor. Así evitas recortes, el
> redimensionado es mínimo y el FPS de captura es más estable.

Si no hay pantalla (servidor headless o `$DISPLAY` ausente), el comando
termina con mensaje claro y código `1`, sin traceback:

```
Error de captura: No se pudo inicializar la captura de pantalla: ...
```

### Juntar imágenes con `capture-snap`

Para el futuro detector (Paso 4) podés juntar frames etiquetables:

```bash
python -m cs2bot.main capture-snap --count 5 --interval 1.0
# carpeta explícita
python -m cs2bot.main capture-snap --count 20 --interval 0.5 --out-dir data/frames/mis_fotos
```

Guarda PNG numerados `frame_000001.png` ... en
`data/frames/<YYYYmmdd_HHMMSS>/` por defecto (`data/` ya está en
`.gitignore`). También respeta `assert_safe_environment()` y maneja
`Ctrl+C` y `CaptureError` sin traceback.

### Arquitectura del módulo

- `FPSMeter(window, clock)`: promedio móvil de FPS, `tick()` + `fps`.
- `FrameLimiter(target_fps, clock, sleep)`: `wait()` duerme
  `intervalo - tiempo_consumido`, no intervalo fijo.
- `ScreenCapture(config)`: usa `capture.monitor` (índice mss, 1 = primario)
  y `width`/`height`; si el monitor es de otro tamaño lo redimensiona con
  `cv2.INTER_AREA`. Valida el índice en el constructor y lista los
  disponibles si no existe. No comparte `mss` entre threads (se crea
  perezoso por thread).
- `iter_frames(capture, target_fps, max_frames, max_seconds)`: generador
  simple que respeta `FrameLimiter`.

## Control de teclado y mouse

El controlador envía entrada **solo por `SendInput` de Windows**,
usando **scancodes** (set 1) para teclado y `MOUSEEVENTF_MOVE` para mouse.
No usa `pydirectinput`, `pynput`, `keyboard` ni `pyautogui`: **solo `ctypes`**
y la stdlib. En Linux/Mac el módulo importa, pero al intentar enviar
entrada real lanza `InputError` con mensaje claro y código `1` sin traceback.

**Tres mecanismos de seguridad:**

1. **Tecla de emergencia global** (`config.input.emergency_key`, default `f10`):
   hilo daemon con `GetAsyncKeyState` (global, sin admin, sin foco) que
   dispara un `threading.Event`, ejecuta callbacks y termina. La siguiente
   acción lanza `EmergencyStopError`.
2. **Chequeo de foco de ventana**: antes de cada acción verifica que la
   ventana en primer plano contenga `config.game.window_title`
   (`Counter-Strike 2`, case-insensitive) vía `GetForegroundWindow`/
   `GetWindowTextW`. Si no, lanza `WindowNotFocusedError` sin enviar nada.
   Desactivable con `--allow-any-window` (solo para probar en Bloc de notas).
3. **Límite de movimiento de mouse**: `MAX_MOUSE_STEP = 200` px por llamada,
   con redondeo a `int`.

Al dispararse la emergencia, el `Controller` ejecuta `release_all` vía
callback (suelta teclas/botones incluso si el hilo principal está en
`pause`/`hold`), y las esperas son interrumpibles con
`emergency.wait(timeout)` en lugar de `time.sleep`.

### Validar en tu PC

1. **Tecla de emergencia** (no envía entrada):
   ```bash
   python -m cs2bot.main input-emergency-test --seconds 10
   ```
   Presioná `f10` (o la configurada) y debe responder `¡Emergencia detectada!`.

2. **Bloc de notas** (movimiento visible sin riesgo):
   ```bash
   python -m cs2bot.main input-test --allow-any-window --countdown 3
   # o en seco:
   python -m cs2bot.main input-test --dry-run --countdown 0
   ```
   Abrí el Bloc de notas y enfocarlo en la cuenta regresiva. Debe caminar
   `w`, mover mouse, saltar, agacharse y clickear.

3. **CS2 real** (solo local offline contra bots con `-insecure`):
   ```bash
   python -m cs2bot.main input-test --countdown 5
   ```
   Con la partida enfocada, hace la misma secuencia corta y reversible.

Si el comando termina con `Error de entrada: solo está soportado en Windows`
es porque estás en Linux/Mac: usá `--dry-run` (imprime eventos simulados y
sale con `0`).

**Avisos importantes:**
- Si CS2 corre **como administrador**, la terminal también debe correr como
  administrador (UIPI bloquea `SendInput` de procesos de menor privilegio).
- Desactivá **“Mejorar precisión del puntero”** (Enhance pointer precision)
  en Windows para que el movimiento relativo sea predecible; la calibración
  absoluta queda para un paso posterior.
- En Linux/Mac, `input-test` sin `--dry-run` termina con mensaje claro y
  código `!=0` sin traceback.

## Partida contra bots

Genera dos `.cfg` locales para una partida contra bots sin tocar la carpeta
del juego. El proyecto **nunca escribe dentro de `steamapps`** ni lanza el
juego: vos copiás los archivos a mano y ejecutás los comandos en la consola.

### Presets

- **dm** (Deathmatch, `bots=8`, `freezetime=2`, `roundtime=10`, con respawn):
  `game_type 1` / `game_mode 2`, `mp_respawn_immunitytime 0`.
- **comp** (competitivo 5v5, `bots=9`, `freezetime=15`, `roundtime=2`):
  `game_type 0` / `game_mode 1`, `mp_roundtime_defuse` incluido.
- **duel** (1v1 competitivo, `bots=1`, `freezetime=5`, `roundtime=2`):
  `game_type 0` / `game_mode 1`, duel.

Todos los presets usan `sv_lan 1`, `bot_difficulty 1` (0-3), `mp_maxrounds 30`,
`mp_autoteambalance 0`/`mp_limitteams 0`, y sin `warmup` por defecto
(`mp_warmuptime 0`). Con `--cheats` se añade `sv_cheats 1`, `mp_buy_anywhere 1`
y `mp_startmoney 16000` (solo para pruebas, documentado en el cfg).

```bash
python -m cs2bot.main match-cfg --preset dm
python -m cs2bot.main match-cfg --preset comp --map de_mirage --bots 5 --difficulty 2
python -m cs2bot.main match-cfg --preset duel --cheats --warmup --out-dir /tmp/match
python -m cs2bot.main launch-options
```

### Flujo de 5 pasos

1. **Copiá ambos cfg a mano** a:
   `<Steam>/steamapps/common/Counter-Strike Global Offensive/game/csgo/cfg/`
   (en CS2 sigue llamándose `csgo`).
2. **Launch options** (siempre incluye `-insecure`):
   ```bash
   python -m cs2bot.main launch-options
   # ejemplo: -insecure -novid -console -windowed -noborder -w 1280 -h 720
   ```
   Pegá esa línea en Steam → Propiedades de CS2 → Opciones de lanzamiento.
3. En la **consola del menú principal** (`~`), ejecutá:
   ```
   exec cs2bot_pre
   map de_dust2
   ```
4. Al **cargar el mapa**, en la consola ejecutá:
   ```
   exec cs2bot_match
   ```
5. Opcional, en otra terminal para grabar GSI:
   ```bash
   python -m cs2bot.main gsi-listen --record
   ```

**¿Por qué dos archivos?** `game_type` y `game_mode` (y `sv_lan`/`sv_cheats`)
se fijan **antes** de cargar el mapa, por eso van en `cs2bot_pre.cfg`
(`exec` antes de `map`). Los `mp_*` y `bot_*` se aplican **dentro** del mapa,
por eso van en `cs2bot_match.cfg` (`exec` después de cargar).

> **Advertencia:** los `cvars` de CS2 cambian entre actualizaciones. Si ves
> `Unknown command` al hacer `exec`, es inofensivo pero reportalo para actualizar
> los templates. `cs2bot` nunca genera `connect`, `matchmaking` ni `sv_lan 0`.

## Dataset de enemigos (detector YOLO)

El objetivo de este paso es juntar frames del juego, etiquetar a los enemigos
y preparar un dataset YOLO para entrenar un detector en el Paso 6B (este paso
**no** entrena: solo captura, etiquetado y preparación, sin `ultralytics` ni
`torch`).

> **Dependencia:** `opencv-python>=4.8` (no `headless`) porque el etiquetador
> usa `cv2.imshow`/`namedWindow`/`waitKey`. El paquete `opencv-python` incluye
> `headless` como subconjunto.

### Flujo en 5 pasos

1. **Partida offline** (ver sección anterior): generá los cfg de `match-cfg`
   con preset `dm` (Deathmatch es ideal para recolectar muchas apariciones):
   ```bash
   python -m cs2bot.main match-cfg --preset dm --map de_dust2 --bots 8
   # copiá ambos .cfg a game/csgo/cfg/, launch -insecure -novid -console -windowed -noborder -w 1280 -h 720
   # en consola: exec cs2bot_pre; map de_dust2; exec cs2bot_match
   ```

2. **Recolectá frames** con deduplicación y filtro GSI opcional:
   ```bash
   python -m cs2bot.main collect-frames --seconds 300 --interval 0.5 --min-diff 0.02
   # o con GSI (solo guarda si estás vivo y en partida):
   python -m cs2bot.main collect-frames --seconds 300 --gsi
   # limitar cantidad:
   python -m cs2bot.main collect-frames --seconds 600 --max-frames 500 --out-dir data/frames/mi_sesion
   ```
   Guarda `frame_000001.jpg`... con calidad JPG 95 en `data/frames/<YYYYmmdd_HHMMSS>/`
   + `meta.jsonl` con `{"file","t","gsi":{"map","team","health","round_phase"}}`.
   La deduplicación compara cada frame con el último guardado en gris 64×36 y
   normaliza la diferencia media 0..1; si `< --min-diff` no guarda.
   Con `--gsi` filtra: solo guarda si el último estado GSI es reciente (<2s),
   con vida >0 y con `map.name` presente (no menú). Si en 10s no llega ningún
   payload con `--gsi` avisa: “¿copiaste el cfg? ¿CS2 en partida?”.
   Se puede parar en cualquier momento con **F10** (EmergencyStop, best-effort
   en Linux: no rompe si no está disponible) o Ctrl+C. Muestra progreso cada
   1s y resumen al final. Si falla la captura termina con `Error de captura`
   y código 1 sin traceback y nunca envía input.

3. **Etiquetá** con la GUI OpenCV:
   ```bash
   python -m cs2bot.main label --dir data/frames/20240101_120000
   # solo las sin revisar (default) o todas:
   python -m cs2bot.main label --dir data/frames/20240101_120000 --all
   # cajas muy chicas se ignoran:
   python -m cs2bot.main label --dir data/frames/20240101_120000 --min-size 8
   ```
   Ventana con cajas en **azul (CT, cls 0)** y **naranja (T, cls 1)**, overlay
   con archivo/progreso/clase/ayuda. Mouse: arrastrá para dibujar. Teclas:
   `1` CT, `2` T, `u` deshacer, `c` limpiar, `espacio`/`Enter`/`→` guardar y
   siguiente, `←` anterior, `q`/`Esc` guardar y salir. Modo `--only-unreviewed`
   arranca en la primera sin `.txt` para retomar. Cada imagen guarda
   `frame_*.txt` al lado (YOLO `cls cx cy w h` normalizado 6 decimales);
   si no hay jugadores guardá con `espacio` sin dibujar → `.txt` vacío
   (revisada vacía, no “sin revisar”). Formato **YOLO compatible con
   LabelImg/CVAT/Roboflow** (ultralytics lo consume en Paso 6B).

4. **Estadísticas**:
   ```bash
   python -m cs2bot.main dataset-stats --src data/frames
   ```
   Recursivo, solo cuenta **revisadas** (con `.txt`). Muestra totales,
   revisadas/sin revisar, vacías, cajas por clase y %vacías. Valida cada
   `.txt`: si hay error sale con código 1 y línea `archivo:línea:problema`
   sin generar nada. Avisos: `<100` revisadas, `<50` cajas por clase,
   `>70%` vacías.

5. **Preparación YOLO**:
   ```bash
   python -m cs2bot.main dataset-prepare --src data/frames --out data/dataset --val-fraction 0.2 --block-size 20 --seed 0
   # vista previa:
   python -m cs2bot.main dataset-prepare --src data/frames --out data/dataset --dry-run
   # forzar sobrescritura:
   python -m cs2bot.main dataset-prepare --src data/frames --out data/dataset --force
   ```
   Agrupa frames consecutivos de **cada sesión** en bloques de `--block-size`
   (evita leakage temporal), baraja bloques con `seed` determinista y asigna
   `val_fraction` a validación (garantiza val no vacío si hay ≥2 bloques).
   Copia (no symlink) a `out/images/train|val` y `out/labels/train|val` +
   `dataset.yaml` (`path/train/val/names/nc` con PyYAML). Rechaza si hay
   errores de validación (`archivo:línea:problema` + código 1) o si `out`
   existe no vacío sin `--force`; nunca escribe en `steamapps`
   (`assert_not_steamapps`). `--dry-run` solo reporta sin escribir.

### Guía de etiquetado

- **Qué etiquetar:** todo enemigo **visible** con cuerpo detectable. La caja
  debe encuadrar el **cuerpo visible de cabeza a pies**; si está parcialmente
  oculto pero >30% visible, etiquetá con la caja ajustada a lo visible.
- **Qué ignorar:** cajas <8px de lado (el etiquetador las descarta), o
  siluetas <30% visibles.
- **Clases:** `0` = **CT** (azul), `1` = **T** (naranja). Etiquetá **todas**
  las instancias visibles, **incluidos aliados** si aparecen (el modelo debe
  aprender a distinguirlos; el filtro por equipo queda para después).
- **Negativas:** si no hay jugadores en la imagen, guardá **vacía** con
  `espacio` → se crea `.txt` vacío (revisada sin cajas). Sin `.txt` = sin
  revisar; con `.txt` vacío = revisada negativa.
- **Variedad:** cambiá de **mapas, distancias, ángulos, iluminación y skins**
  para que el detector generalice. Evitá 500 frames casi idénticos del mismo
  pasillo.
- **Cantidad:** **300** imágenes revisadas es el mínimo para ver algo;
  **1000+** con variedad es decente. Revisá `dataset-stats` y apuntá a
  >50 cajas por clase y <70% vacías.

> **Aviso:** `data/` y `runs/` están en `.gitignore`. **No subas** frames ni
> datasets a GitHub. Si `dataset-prepare` falla por validación, corregí el
> `.txt` indicado (`archivo:línea:problema`) antes de reintentar.
