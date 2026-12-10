Fixtures showpos reales - formato pares PNG + TXT (ASCII)
=====================================================

Ubicacion: tests/fixtures/showpos_real/
  <nombre>.png  - recorte ROI nativo (resolucion real, ej 500x104 @1080p).
                Puede incluir linea name cortada arriba (0-19, 79% plantilla).
                No recortar ni escalar.
  <nombre>.txt  - lineas literales como aparecen en pantalla, sin name/stamina.

Ejemplo txt (3 lineas, sin name):
  pos:  -346.17 472.15 59.15
  ang:  #### 89.80 0.00
  vel:  0.00 (0.00)

Reglas:
- Cada linea: etiqueta lower + ':' + dos espacios + contenido.
  Etiquetas validas: pos, ang, vel. Ignorar otras (name, stamina, jump, GameTime).
- Cada caracter es una celda (paso fraccionario ~17.06 px). El contenido alinea
  con el ROI: x0 = columna primer pixel blanco mas a la izquierda; celda k en
  x0 + k*char_step (round al recortar).
- '#' marca celda tapada (pitch bajo cartel naranja "Medio alto"). No se usa para
  plantillas y en lectura esperada ese valor es None. Ej: "####" tapa pitch.
- Dos espacios despues de ':' son parte del formato (etiqueta 6 celdas: "pos:  ").
- Numeros: formato -?\d+\.\d+ (dos decimales). Vel incluye "(0.00)" opcional.
- Parser: tokens en orden izquierda->derecha: numeros o bloques '#'+ -> valores.
  pos: tokens[0]=x, [1]=y, [2]=z
  ang: tokens[0]=pitch, [1]=yaw, [2]=roll (roll suele 0.00)
  vel: tokens[0]=vel

Loader: tests/showpos_fixtures.py
  parse_fixture_txt(path) -> dict {x,y,z,pitch,yaw,roll,vel,raw_lines}
  list_fixtures(dir) -> list[(png,txt,expected)] - salta si no hay PNG
  Los tests con imagenes reales se saltan con motivo claro si la carpeta no tiene PNG.
  El usuario local tendra real_01.png/real_01.txt (sin commit).

Notas sandbox:
- Sin CS2/Windows no hay fixtures reales, los tests se saltan (SKIPPED).
- showpos-debug sobre ROI real 672x151 dio: blanco_casi_puro 2.32% blancos;
  4 lineas: 0-19 name cortada 79%, 27-51 pos 24px, 54-83 ang 29px (cartel naranja
  pegado), 91-115 vel 24px; char_step 17.06. Stamina verde no detectada. Sin npz
  no hay OCR (solo celdas).
- models/showpos_glyphs.npz no existe en repo limpio; se genera via
  showpos-templates --from-fixtures.
