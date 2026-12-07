# cs2bot — experimento de agente que juega CS2 contra bots

Proyecto de **investigación** en Python para desarrollar un agente que juega
Counter-Strike 2 de forma automática **solo contra bots**, en un servidor
local **offline**, con el juego lanzado con `-insecure` (sin VAC).

El agente percibe el juego únicamente mediante **Game State Integration (GSI,
oficial)** y **captura de pantalla**, y actúa con **inputs simulados** de
teclado y ratón. Hoy el proyecto incluye la configuración, los chequeos de
seguridad, el receptor de GSI y un grabador de estados (`gsi.jsonl`); la
captura de pantalla, el control de input y la lógica del agente todavía no
están implementados.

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
│   ├── safety.py             # chequeos de seguridad
│   ├── logging_setup.py      # logging a consola y a logs/app.log
│   ├── main.py               # CLI con typer
│   └── gsi/
│       ├── __init__.py
│       ├── models.py         # modelos pydantic tolerantes del payload GSI
│       ├── cfg.py            # genera gamestate_integration_cs2bot.cfg
│       ├── server.py         # receptor HTTP local (solo stdlib)
│       └── recorder.py       # graba estados a runs/<fecha>/gsi.jsonl
├── tests/
│   ├── fixtures/
│   │   └── gsi_sample.json   # payload realista de GSI de CS2
│   ├── test_safety.py
│   ├── test_gsi_models.py
│   ├── test_gsi_cfg.py
│   ├── test_gsi_server.py
│   └── test_gsi_recorder.py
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
