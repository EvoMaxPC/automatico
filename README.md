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
│   │   ├── classes.py        # CLASS_NAMES=("ct","t") cls0 CT cls1 T
│   │   ├── detector.py       # Detection, aim_point, UltralyticsBackend, Detector, filter
│   │   └── training.py       # build_train_args, preflight_dataset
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
│   ├── test_cli_help.py
│   ├── test_detector.py
│   ├── test_training.py
│   ├── test_import_isolation.py
│   └── test_detector_cli.py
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
| `keys`       | `forward`      | `w`                    |
| `keys`       | `back`         | `s`                    |
| `keys`       | `left`         | `a`                    |
| `keys`       | `right`        | `d`                    |
| `keys`       | `jump`         | `space`                |
| `keys`       | `crouch`       | `ctrl`                 |
| `keys`       | `walk`         | `shift`                |
| `keys`       | `reload`       | `r`                    |
| `keys`       | `use`          | `e`                    |
| `experiment` | `output_dir`   | `runs`                 |

El archivo se valida con pydantic al arrancar; si falta una sección o un
valor no es válido, la CLI termina con un error claro. Las teclas de `keys`
deben coincidir con las que tenés configuradas en CS2 (si cambiaste agacharse
a SHIFT, poné `keys.crouch: shift` y `keys.walk: ctrl` como en este repo); si
un nombre no existe en el mapa de scancodes, verás el error `Tecla desconocida`
con la lista de válidas.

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
   # diagnóstico: solo mouse 600px sin vuelta para ver la cámara
   python -m cs2bot.main input-test --allow-any-window --dry-run --countdown 0 --only mouse --mouse-px 600 --no-mouse-return
   ```
   Abrí el Bloc de notas y enfocarlo en la cuenta regresiva. Debe caminar
   `w`, mover mouse, saltar, agacharse y clickear.

3. **CS2 real** (solo local offline contra bots con `-insecure`):
   ```bash
   python -m cs2bot.main input-test --countdown 5
   # diagnóstico: cámara muy sutil → probar giro visible
   python -m cs2bot.main input-test --only mouse --mouse-px 600 --no-mouse-return
   # diagnóstico: agacharse más visible
   python -m cs2bot.main input-test --only crouch --hold 1.0
   ```
   Con la partida enfocada, hace la misma secuencia corta y reversible.
   Opciones de diagnóstico: `--mouse-px N` (1..1500, default 60) y `--hold SEGUNDOS` (0.05..3.0, default 0.3) controlan la distancia del mouse y la duración de w/ctrl; `--only {all,walk,mouse,jump,crouch,click}` (default all) ejecuta solo ese paso con numeración 1/N; `--mouse-return/--no-mouse-return` (default --mouse-return) evita que el giro se cancele; `--crouch-key NOMBRE` (default: `keys.crouch` de la config) elige la tecla de agacharse (debe coincidir con CS2, ej. `shift` en este repo) y se muestra como `agacharse 2.0s (shift)`.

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
2. **Launch options** (siempre incluye `-insecure` y ahora `-condebug` para getpos): el juego debe ocupar todo el monitor.
   ```bash
   python -m cs2bot.main launch-options
   # ejemplo: -insecure -novid -console -windowed -noborder -condebug
   ```
   Pegá esa línea en Steam. `-condebug` crea `...\game\csgo\console.log` en vivo (~1 s delay) que `getpos` lee para posición precisa. `cs2bot_match.cfg` ya incluye `bind f6 "getpos"` y `sv_cheats 1`; el agente pulsa F6 a ~5 Hz cuando CS2 está al frente y no estás muerto, y lee a 20 Hz. Si ves `pos_valid=false` o `getpos.txt` vacío, verificá `sv_cheats 1` y que `console.log` exista.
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

> **Partida continua:** `cs2bot_match.cfg` fija `mp_roundtime 60`,
> `mp_roundtime_defuse 60`, `mp_roundtime_hostage 60`, `mp_timelimit 0`,
> `mp_maxrounds 0` y `mp_ignore_round_win_conditions 1` para que el reloj no
> termine la partida (vimos 3:57 → fin por tiempo). No incluye
> `mp_restartgame`; si la partida ya estaba en curso, escribí una vez en la
> consola `mp_restartgame 1` para que el reloj tome el valor nuevo.

> **Advertencia:** los `cvars` de CS2 cambian entre actualizaciones. Si ves
> `Unknown command` al hacer `exec`, es inofensivo pero reportalo para actualizar
> los templates. `cs2bot` nunca genera `connect`, `matchmaking` ni `sv_lan 0`.
> `mp_do_warmup_period` fue retirado por dar `Unknown command`.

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
   con preset `dm` (Deathmatch es ideal para recolectar muchas apariciones): el juego debe ocupar todo el monitor porque la captura toma el monitor completo.
   ```bash
   python -m cs2bot.main match-cfg --preset dm --map de_dust2 --bots 8
   # con --deploy copia a game/csgo/cfg/ (única escritura permitida), sin --deploy copiá a mano; launch -insecure -novid -console -condebug -windowed -noborder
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

## Detector de enemigos (YOLO)

Entrena y usa un detector YOLO que distingue **jugadores/bots por equipo** (`ct`/`t`). No decide quién es enemigo: eso lo hace el **agente del Paso 7** usando el equipo propio que da GSI. El detector solo reconoce “hay un CT/T aquí”.

### Instalación del extra

```bash
pip install -e .              # base (sin ultralytics)
pip install -e ".[vision]"    # con detector (ultralytics>=8.3)
```

> **Windows - GPU vs CPU:** `pip` instala por defecto `torch` **solo CPU**. Si tenés una GPU NVIDIA y querés usar CUDA, instalá `torch` con CUDA **antes** del extra, con el comando exacto que indica [pytorch.org](https://pytorch.org/get-started/locally/) según tu versión de CUDA (no uses un comando genérico desactualizado). Verificá la GPU con:
> ```bash
> python -c "import torch; print(torch.cuda.is_available())"
> ```
> Si devuelve `False` usarás CPU (muy lento para entrenar).

Ultralytics descarga los pesos base `yolov8n.pt` (o el que elijas con `--model`) **de Internet la primera vez**; está documentado también en `--help` de `detector-train`.

### Flujo

1. **Entrenar:**
   ```bash
   python -m cs2bot.main detector-train --data data/dataset/dataset.yaml --model yolov8n.pt --epochs 50 --imgsz 640 --batch 16 --device auto --project runs/detect --name cs2bot --patience 20
   # con pocos datos probá 10 épocas para humo:
   python -m cs2bot.main detector-train --data data/dataset/dataset.yaml --epochs 3 --imgsz 640 --yes
   ```
   - Corre `preflight_dataset`: verifica que `data.yaml` tenga `path/train/val/names`, que `images/train|val` existan con imágenes y que cada imagen tenga su `.txt` en `labels/`, que `names` coincida con `CLASS_NAMES`. Errores → lista y `exit 1`. Avisos si `train<100` o `val<20` → muestra y pide confirmación (salvo `--yes`).
   - Imprime dispositivo elegido (`auto` → `0` si `torch.cuda.is_available()` sino `cpu`). Si es `cpu` avisa que va a ser **MUY lento** y sugiere bajar `--epochs/--imgsz` o entrenar en **Google Colab** y traer solo `best.pt` a `models/`.
   - Avisa si CS2 está corriendo (compite por GPU, mejor cerrarlo).
   - Al terminar imprime `best.pt` (`runs/detect/cs2bot/weights/best.pt`) y métricas por clase `precision/recall/mAP50/mAP50-95` si están disponibles (si no, las omite).

2. **Evaluar:**
   ```bash
   python -m cs2bot.main detector-eval --weights runs/detect/cs2bot/weights/best.pt --data data/dataset/dataset.yaml --imgsz 640 --device auto
   ```
   Corre `model.val()` y muestra `mp/mr/map50/map` y `maps` por clase.

3. **Predecir:**
   ```bash
   python -m cs2bot.main detector-predict --weights runs/detect/cs2bot/weights/best.pt --image data/frames/demo/frame_000001.jpg --conf 0.25
   python -m cs2bot.main detector-predict --weights runs/detect/cs2bot/weights/best.pt --dir data/frames/demo --conf 0.25 --out-dir runs/predict/20240101_120000
   ```
   Guarda imágenes anotadas con los mismos colores del etiquetador (`ct` azul `t` naranja) y `predictions.jsonl` con `file/detections{cls,name,conf,x1,y1,x2,y2}`.

4. **Benchmark en vivo:**
   ```bash
   python -m cs2bot.main detector-bench --weights runs/detect/cs2bot/weights/best.pt --seconds 15 --conf 0.25 --device auto --save-last /tmp/last.jpg
   ```
   Usa `ScreenCapture` **real** + `Detector` **sin input al juego** (ejecutar CS2 en ventana sin foco no es problema porque no manda input). Reporta FPS de captura, latencia inferencia `avg/p95`, FPS e2e (captura+inferencia) y promedio de detecciones por frame. Guarda opcionalmente último frame anotado. Para con `--seconds` o **F10** (EmergencyStop best-effort en Linux).

### Qué mirar en métricas

- **mAP50 por clase** es la métrica principal. Con pocas imágenes (<200) los números de `val` son **muy ruidosos**: puede dar 0.9 o 0.1 por azar. No confíes en un solo run.
- Si da mal: **más datos y más variedad** (mapas/distancias/iluminación), revisá etiquetas (cajas mal encuadradas, clases invertidas), agregá **imágenes vacías** para bajar falsos positivos (el detector aprende qué NO es jugador).
- **Flip horizontal** por defecto de ultralytics es aceptable para jugadores (izquierda/derecha es simétrico). No uses volteo vertical ni augmentations raras; los defaults están bien.

> **Objetivo del detector:** solo reconoce jugadores/bots por equipo (`ct`/`t`). Decidir quién es enemigo es trabajo del agente del Paso 7, usando el equipo propio que da GSI (si sos CT, enemigos=T y viceversa). No etiquetes “enemigo”/“aliado” en el dataset.

Los pesos `*.pt` no se commitean (`.gitignore` los ignora). Podés entrenar en Colab y traer solo `best.pt` a `models/` o `runs/detect/`.

## Agente (Paso 7)

Agente por reglas que usa **GSI + detector YOLO** para percibir y **controller SendInput** para actuar (solo bots offline, `-insecure`). Reutiliza `capture`, `controller`, `GSI`, `detector` y `config` existentes.

### Calibración (obligatoria una vez)

Mide `counts_per_px` (counts de mouse por píxel) sin asumir sensibilidad/FOV/aceleración.

```powershell
# 1. Calibrar (con CS2 al frente, mirando pared lejana con textura, sin bots)
python -m cs2bot.main agent-calibrate --countdown 5
# Guarda en runs/calibration.json; copiá los valores a config.yaml:
# agent:
#   counts_per_px_x: 12.3456
#   counts_per_px_y: 12.3456
```

Si `counts_per_px_*` sigue en `null` y no hay `runs/calibration.json`, `run` se niega a mover la mira (solo permite `--dry-run`) con mensaje explicando `agent-calibrate`. La calibración se debe repetir si cambia sensibilidad, resolución o FOV.

### Ejecución (Windows PowerShell, en orden)

```powershell
# 2. Dry-run 60s: no envía entrada, solo loguea lo que haría
python -m cs2bot.main run --dry-run --seconds 60 --weights models/v1.pt

# 3. Sin disparar 60s: mueve mira/teclas pero nunca click
python -m cs2bot.main run --no-fire --seconds 60 --weights models/v1.pt

# 4. Completo 120s (hasta F10)
python -m cs2bot.main run --seconds 120 --weights models/v1.pt
# Opcional: overrides
python -m cs2bot.main run --seconds 0 --weights models/v1.pt --conf 0.5 --device auto --save-dir runs/agent/manual
```

Log por frame en `runs/agent/<timestamp>/log.jsonl` (`t`, estado, nº dets crudas/filtradas, blanco, `error_px`, `Action`, latencias) y `resumen.txt` en consola: segundos por estado, FPS e2e, disparos/ráfagas, atascos, pausas por ventana, tiempo en DEAD. Con `--save-dir` guarda hasta 40 `ENGAGE` y 10 `PATROL` anotados.

### Parámetros clave (`config.yaml` -> `agent:`)

- `crosshair_xy: [640,360]` centro de la mira en 1280x720.
- `conf_acquire: 0.45` (crear pista), `conf_keep: 0.30` (mantener), `confirm_frames: 2`, `lost_frames: 6`.
- `ignore_zones`: 7 rectángulos normalizados (minimapa, barra superior, killfeed, puntos izquierda, chat inferior, HUD inferior, viewmodel). Se ignora si el centro de la caja cae dentro.
- `aim_height_frac: 0.18` (punto de apuntado `y1+0.18*alto`, `x` centro).
- `counts_per_px_x/y: null` (exige calibración), `aim_gain: 0.6`, `aim_deadzone_px: 2`, `max_step_counts: 400`.
- `fire_tolerance_frac: 0.35` (dispara si `|err_x| < 0.35*ancho/2` y `|err_y| < 0.35*alto/2`), `shot_interval_ms: 140`, `burst_max: 3`, `burst_pause_ms: 300`.
- `latency_comp_ms: 150` (tras mover mouse se ignoran frames con `t < t_move+latencia`).
- `patrol`: `yaw_sweep_counts: 300`, `turn_interval_s: [3,6]`, `strafe_*`, `stuck_diff_threshold: 2.5`, `stuck_frames: 30`, etc.

**Ajustes:**
- Si oscila: bajar `aim_gain` (0.4-0.5).
- Si lento: subir `aim_gain` (0.7-0.8) o `counts_per_px`.
- Si dispara a muertos/cartel: subir `conf_acquire` (0.5-0.6).

### Limitaciones conocidas

- ~9 FPS e2e (captura 54ms + inferencia 56ms en serie; se espera mejorar con captura paralela).
- Falsos positivos: cuerpos muertos (conf ~0.3), cartel `+N PUNTOS`, cajas duplicadas (cuerpo+torso) — mitigado con NMS IoU 0.5 + IoMin>0.8 y `ignore_zones`.
- Calibración sensible a cambios de sensibilidad/resolución/FOV.
- `GetForegroundWindow` solo Windows; en Linux se asume CS2 al frente.
- GSI heartbeat 10s: stale solo >15s, no 2s.

## Experimentos

Corre **N episodios consecutivos** en la **misma partida abierta** (no lanza ni reinicia el juego) para comparar configuraciones. Cada episodio es una ventana de tiempo con `run_agent_loop` reutilizado; entre episodios hay pausa con cuenta regresiva. Respeta **F10** (corta todo y guarda lo hecho, `completed=false`) y las pausas por ventana existentes. No lee memoria ni nada fuera de **GSI + captura + SendInput**.

### Uso

```bash
# 3 episodios de 60s con pausa 5s (defaults)
python -m cs2bot.main experiment --name baseline --episodes 3 --episode-seconds 60 --pause-seconds 5 --weights models/v1.pt --dry-run

# override de config validado con pydantic (falla claro si la clave no existe)
python -m cs2bot.main experiment --name gain04 --episodes 3 --set agent.aim_gain=0.4 --dry-run
python -m cs2bot.main experiment --name gain06 --episodes 3 --set agent.aim_gain=0.6 --dry-run

# comparar dos experimentos
python -m cs2bot.main experiment-compare runs/experiments/gain04_20240101_120000 runs/experiments/gain06_20240101_121000
# o guardar
python -m cs2bot.main experiment-compare runs/experiments/gain04_* runs/experiments/gain06_* --output compare.md
```

**Salida** en `runs/experiments/<name>_<timestamp>/`:
- `config_efectiva.yaml` (con overrides)
- `episode_01/`, `episode_02/`... cada uno con `log.jsonl` y `resumen.txt` habituales
- `episodes.csv` (una fila por episodio), `summary.json`, `report.md`

**Métricas por episodio** (`episodes.csv` columnas):
`episode, kills, deaths, assists, damage, shots, bursts, shots_per_kill, time_PATROL, time_ACQUIRE, time_ENGAGE, time_SEARCH, time_RELOAD, time_DEAD, time_STUCK_MANEUVER, episodes_PATROL, episodes_ACQUIRE, episodes_ENGAGE, episodes_SEARCH, episodes_RELOAD, episodes_DEAD, episodes_STUCK_MANEUVER, stuck_total, stuck_by_time, stuck_by_motion, stuck_maneuver_s, acquire_timeouts, paused, paused_time, dead_time, fps, median_err_x_engage, pct_engage_under_15, median_latency_e2e_ms, stats_reset`

`stuck_total` = maniobras de destrabe totales; `stuck_by_time` = forzadas por `patrol_max_straight_s`; `stuck_by_motion` = por `motion_score` (`stuck_total - stuck_by_time`); `stuck_maneuver_s` = segundos acumulados en `STUCK_MANEUVER`.

`kills/deaths/assists/damage` son **delta GSI robusto** entre inicio y fin: se toma snapshot solo si es reciente (<3 s, espera hasta 3 s si hace falta, si no queda `null`); si `final < inicial` (reinicio/cambio mapa) se pone `null` y `stats_reset=true` (nunca negativo); `damage` (`player.state.round_totaldmg`, **por ronda**) solo se calcula si `map.round` es el mismo al inicio y fin, si cambia o el modelo no tiene `map.round` queda `null`. La mayoría de partidas casuales exponen `kills/deaths/assists` pero **no** daño total, por lo que `damage` suele ser `null`.

`summary.json` agrega por métrica `mean, std, min, max, n` ( `n`= episodios con valor no-null, cálculo solo sobre esos; si `n=0` todo `null`) + metadatos `episodes_completed, episodes_requested, completado, weights, commit, config, fecha`.

**Comparación** (`experiment-compare`) lee dos carpetas, imprime tabla markdown `A | B | diff | diff%` de las medias; avisa si hay `<3` episodios por lado y también si alguna métrica tiene `n<3` en alguno de los lados.

> **Nota:** comparar `aim_gain 0.4` vs `0.6` solo tiene sentido con `>=3` episodios por lado, la varianza con 1-2 es muy alta.
