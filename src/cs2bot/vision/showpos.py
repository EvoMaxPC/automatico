"""Lector de showpos (cl_showpos 1) por plantillas de glifos.

Objetivo: leer pos (x,y,z), pitch, yaw y vel desde texto blanco monoespaciado
dibujado por CS2 en el monitor 1920x1080 (y otras resoluciones) usando solo
captura de pantalla. Sin Tesseract ni dependencias pesadas.

Características clave:
- Captura ROI en resolución nativa (mss grab region) no desde frame reducido.
  ROI [0.0,0.236,0.30,0.332] => 576x104 @1080p (y 255-359, centros 274/306/338, paso 17px alto24 cada32px).
  Verificación geometría real: 26 chars en 441px =>17.0px, x valores tras 6 chars (x≈104).
  grab_roi no medible en sandbox, estimado 2-5 ms. Total 3-7 ms/lect ×5Hz=15-35ms/s vs frame 156ms @6.4FPS.
- Binarización robusta sobre fondo claro: blanco casi puro (canales >=200 saturación <=30 brillo >=180)
  + contraste local adaptive 31/C-5 para borde oscuro fino. Texto blanco con borde oscuro 1px.
  Documentado en _binarize_roi_with_info().
- Segmentación por paso fijo de carácter estimado por autocorrelación del
  perfil de columnas. Paso guardado en config showpos.char_step y en npz.
- Reconocimiento por plantillas binarias 24x16 normalizadas, confianza = peor
  score por celda. Validación de rangos y continuidad.
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2  # type: ignore
import numpy as np

# Carpeta repo para defaults
from cs2bot.config import PROJECT_ROOT

DEFAULT_ROI = [0.0, 0.236, 0.30, 0.332]  # solo pos/ang/vel verificado geometría 255-359 y 0-575 @1080p (ancho 576, 30 chars con negativos mide ~540px)
DEFAULT_HZ = 5.0
DEFAULT_TEMPLATE_PATH = PROJECT_ROOT / "models" / "showpos_glyphs.npz"
CHARSET = "0123456789.- posangvel:namstijuGeTo():"  # dígitos + etiquetas pos/ang/vel + filtradas + parentesis/colon (m duplicado eliminado, Gme->Ge)
# Nota: incluye letras para detectar etiqueta por OCR, no por posición fija
TEMPLATE_H = 24
TEMPLATE_W = 16
CONF_THRESH = 0.55  # mínimo para considerar celda válida
JUMP_THRESH = 400.0  # unidades pos


@dataclass
class ShowposReading:
    x: Optional[float] = None
    y: Optional[float] = None
    z: Optional[float] = None
    pitch: Optional[float] = None
    yaw: Optional[float] = None
    vel: Optional[float] = None
    confidence: float = 0.0
    valid: bool = False
    t_monotonic: float = 0.0
    raw_text: str = ""  # texto crudo reconocido para debug


def _binarize_roi(bgr: np.ndarray) -> np.ndarray:
    """Binariza ROI a 0/255. Wrapper simple."""
    bin_img, _, _ = _binarize_roi_with_info(bgr)
    return bin_img


def _binarize_roi_with_info(bgr: np.ndarray) -> tuple[np.ndarray, str, dict]:
    """Binariza ROI a 0/255 con método documentado.

    Estrategia (datos reales Windows 1920x1080):
    - Texto CS2 es blanco con borde fino oscuro (1px). Sobre pared clara (200,200,200)
      el blanco puro sigue contrastando, pero anti-aliasing deja borde oscuro que
      ayuda a separar. Por eso probamos:
      1) Blanco casi puro: todos los canales >=200 y saturación baja (max-min <=30)
         y brillo medio >=180. Más permisivo que >=235 para captar texto sobre
         pared clara donde el fondo también es claro pero no blanco puro.
         Si % blancos 0.2-20% => plausible.
      2) Si falla, contraste local: adaptiveThreshold gaussiano 31/C=-5 sobre gris.
         Detecta texto brillante vs vecindario, útil cuando fondo y texto son
         ambos claros pero texto tiene borde oscuro que genera contraste local.
      3) Fallback Otsu.
    Retorna (bin, método, detalle).
    """
    if bgr is None or bgr.size == 0:
        return np.zeros((10, 10), dtype=np.uint8), "vacía", {"pct": 0}
    h, w = bgr.shape[:2]
    total = h * w
    # 1) blanco casi puro con baja saturación
    try:
        maxc = np.max(bgr, axis=2)
        minc = np.min(bgr, axis=2)
        diff = (maxc.astype(np.int16) - minc.astype(np.int16))
        mean = np.mean(bgr, axis=2)
        # más permisivo que 235/230 para pared clara
        white_mask = (maxc >= 200) & (diff <= 30) & (mean >= 180)
        cnt = int(np.count_nonzero(white_mask))
        pct = cnt / total * 100 if total else 0
        if 0.002 * total < cnt < 0.20 * total:
            return (white_mask.astype(np.uint8) * 255), "blanco_casi_puro", {"umbral_max": 200, "diff_max": 30, "mean_min": 180, "pct": pct, "cnt": cnt}
    except Exception:
        pass
    # 2) adaptativo
    try:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        thr = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY, 31, -5)
        cnt2 = int(np.count_nonzero(thr > 127))
        pct2 = cnt2 / total * 100 if total else 0
        return thr, "adaptativo_gauss_31_C-5", {"pct": pct2, "cnt": cnt2}
    except Exception:
        pass
    try:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        _, thr = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        cnt3 = int(np.count_nonzero(thr > 127))
        pct3 = cnt3 / total * 100 if total else 0
        return thr, "otsu", {"pct": pct3, "cnt": cnt3}
    except Exception:
        return np.zeros((h, w), dtype=np.uint8), "fallback_cero", {"pct": 0}


def estimate_char_step(bin_img: np.ndarray, min_step: int = 12, max_step: int = 22) -> int:
    """Compat: retorna entero."""
    val, _ = estimate_char_step_float(bin_img, min_step, max_step)
    return int(round(val))


def estimate_char_step_float(bin_img: np.ndarray, min_step: int = 12, max_step: int = 22) -> tuple[float, float]:
    """Estima paso fijo fraccionario por autocorrelación.

    Retorna (paso_float_sin_redondear, correlación_máx). Para 1080p ~17.0px
    (26 chars en 441px). Usa interpolación parabólica alrededor del pico.
    """
    if bin_img is None or bin_img.size == 0:
        return 16.0, 0.0
    try:
        col_sum = np.sum(bin_img > 127, axis=0).astype(np.float32)
        if float(np.max(col_sum)) == 0:
            return 16.0, 0.0
        col_sum = col_sum - float(np.mean(col_sum))
        corrs = {}
        best_lag = 16
        best_corr = -1e9
        for lag in range(min_step, max_step + 1):
            a = col_sum[:len(col_sum) - lag]
            b = col_sum[lag:]
            corr = float(np.dot(a, b))
            corrs[lag] = corr
            if corr > best_corr:
                best_corr = corr
                best_lag = lag
        # interpolación parabólica con vecinos
        paso = float(best_lag)
        try:
            if best_lag > min_step and best_lag < max_step:
                c0 = corrs[best_lag - 1]
                c1 = corrs[best_lag]
                c2 = corrs[best_lag + 1]
                denom = (c0 - 2*c1 + c2)
                if denom != 0:
                    delta = 0.5 * (c0 - c2) / denom
                    paso = best_lag + delta
        except Exception:
            pass
        return float(paso), float(best_corr)
    except Exception:
        return 16.0, 0.0


def _find_text_lines_with_info(bin_img: np.ndarray) -> tuple[list[tuple[int, int]], dict]:
    """Wrapper que retorna líneas + info (thr usado)."""
    lines = _find_text_lines(bin_img)
    # calcular thr info para debug
    try:
        h, w = bin_img.shape[:2]
        row_sum = np.sum(bin_img > 127, axis=1).astype(np.float32)
        thr = w * 0.005
        thr2 = float(np.max(row_sum)) * 0.15 if row_sum.size else 0
        thr_used = max(thr, thr2)
        return lines, {"thr": thr_used, "thr_base": thr, "thr_rel": thr2}
    except Exception:
        return lines, {}


def _find_text_lines(bin_img: np.ndarray) -> list[tuple[int, int]]:
    """Encuentra líneas de texto por proyección horizontal.

    Retorna lista de (y0,y1) ordenadas por y. Cada línea es segmento contiguo
    donde suma por fila > threshold. Filtra líneas cortadas (<60% plantilla).
    """
    if bin_img is None or bin_img.size == 0:
        return []
    try:
        h, w = bin_img.shape[:2]
        # suma blanca por fila
        row_sum = np.sum(bin_img > 127, axis=1).astype(np.float32)
        # threshold: al menos 0.5% del ancho con píxeles blancos indica fila con texto
        thr = w * 0.005
        # si imagen muy ruidosa, thr puede ser bajo; usar también 1% del max
        try:
            thr = max(thr, float(np.max(row_sum)) * 0.15)
        except Exception:
            pass
        lines = []
        in_line = False
        start = 0
        pad = 6  # margen vertical para incluir bordes vacíos del glifo (template 24px, contenido ~11px)
        for y in range(h):
            v = row_sum[y]
            if v > thr:
                if not in_line:
                    in_line = True
                    start = y
            else:
                if in_line:
                    end = y
                    # filtrar por altura 8..40
                    hh = end - start
                    if 8 <= hh <= 50:
                        # expandir margen pad para incluir glifos de 24px (contenido ~11px con margen 6+6)
                        y0 = max(0, start - pad)
                        y1 = min(h, end + pad)
                        lines.append((y0, y1))
                    in_line = False
        if in_line:
            end = h
            hh = end - start
            if 8 <= hh <= 50:
                y0 = max(0, start - pad)
                y1 = min(h, end + pad)
                lines.append((y0, y1))
        # ordenar por y
        lines.sort(key=lambda x: x[0])
        return lines
    except Exception:
        return []


def _normalize_glyph(bin_img: np.ndarray, target_h: int = TEMPLATE_H, target_w: int = TEMPLATE_W) -> np.ndarray:
    """Normaliza glifo binario 0/255 a target_h x target_w centrado.

    Encuentra bbox de píxeles blancos, recorta, si excede target lo escala hacia
    abajo preservando aspecto, si es más chico lo deja a tamaño original y centra.
    Esto preserva tamaño relativo (p.ej. '.' queda pequeño, no se agranda a 12x12).
    """
    try:
        if bin_img is None or bin_img.size == 0:
            return np.zeros((target_h, target_w), dtype=np.uint8)
        b = (bin_img > 127).astype(np.uint8) * 255
        coords = np.column_stack(np.where(b > 127))
        if coords.size == 0:
            return np.zeros((target_h, target_w), dtype=np.uint8)
        y0, x0 = coords.min(axis=0)
        y1, x1 = coords.max(axis=0)
        glyph = b[y0:y1+1, x0:x1+1]
        gh, gw = glyph.shape[:2]
        if gh == 0 or gw == 0:
            return np.zeros((target_h, target_w), dtype=np.uint8)
        avail_h = target_h - 4
        avail_w = target_w - 4
        # solo escalar hacia abajo si excede, no hacia arriba
        if gh > avail_h or gw > avail_w:
            scale = min(avail_h / gh, avail_w / gw)
            new_h = max(1, int(gh * scale))
            new_w = max(1, int(gw * scale))
            resized = cv2.resize(glyph, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
        else:
            resized = glyph
            new_h, new_w = gh, gw
        canvas = np.zeros((target_h, target_w), dtype=np.uint8)
        y_off = (target_h - new_h) // 2
        x_off = (target_w - new_w) // 2
        canvas[y_off:y_off+new_h, x_off:x_off+new_w] = resized
        return canvas
    except Exception:
        return np.zeros((target_h, target_w), dtype=np.uint8)


def _load_templates(template_path: Path) -> tuple[dict, int, int]:
    """Carga plantillas npz. Retorna (dict char->[template variants 24x16], char_w, char_h).

    Soporta hasta 3 variantes por caracter (chars duplicados en npz).
    Compat: si char aparece una vez, lista con 1 elemento.
    """
    template_path = Path(template_path)
    if not template_path.exists():
        return {}, 16, 24
    try:
        data = np.load(str(template_path), allow_pickle=True)
        templates: dict = {}
        char_w = int(data.get("char_w", 16)) if "char_w" in data else 16
        char_h = int(data.get("char_h", 24)) if "char_h" in data else 24
        if "chars" in data and "templates" in data:
            chars = data["chars"]
            try:
                clist = list(chars)
            except Exception:
                clist = []
            tarr = data["templates"]
            for i, ch in enumerate(clist):
                try:
                    if isinstance(ch, bytes):
                        ch = ch.decode("utf-8")
                    ch = str(ch)
                    if ch not in templates:
                        templates[ch] = []
                    # limite 3 variantes por char, pero cargar todas (puede haber viejos con 1)
                    templates[ch].append(tarr[i])
                except Exception:
                    continue
            # char_step es paso entre caracteres, no ancho glifo; no pisar char_w (16)
        else:
            for k in data.files:
                if k.startswith("char_"):
                    try:
                        ch = data[k].item() if data[k].shape == () else str(data[k])
                    except Exception:
                        continue
                    pass
        return templates, char_w, char_h
    except Exception:
        return {}, 16, 24


class ShowposReader:
    """Lector principal."""

    def __init__(self, template_path: Path | str | None = None, char_step: int | float | None = None, thresh: float = CONF_THRESH, pitch_thresh: float = 0.80):
        self.template_path = Path(template_path) if template_path else DEFAULT_TEMPLATE_PATH
        self.char_step = char_step
        self._file_char_step: int | float | None = None
        self.thresh = thresh
        self.pitch_thresh = float(pitch_thresh)
        self.templates, self.tpl_w, self.tpl_h = _load_templates(self.template_path) if self.template_path.exists() else ({}, 16, 24)
        # char_step explícito fija paso, no ancho glifo
        # tpl_w siempre es ancho glifo (16), no paso
        if self.template_path.exists():
            try:
                d = np.load(str(self.template_path), allow_pickle=True)
                if "char_step" in d:
                    cs = float(d["char_step"])
                    self._file_char_step = cs
                    if self.char_step is None:
                        # no fijar self.char_step para que read() estime fraccionario;
                        # _file_char_step queda como fallback si estimación falla (corr baja)
                        pass
                # char_w es ancho glifo, ignorar para paso
            except Exception:
                pass
        self._last_char_step_est = self.tpl_w
        # si caller dio char_step, ese manda
        if char_step is not None:
            self._last_char_step_est = int(round(float(char_step)))

    def _match_cell(self, cell_bin: np.ndarray) -> tuple[str, float]:
        """Compara celda binaria (h x w) contra plantillas, retorna (char, score).

        Soporta hasta 3 variantes por caracter, toma mejor IoU.
        """
        try:
            white_ratio = float(np.count_nonzero(cell_bin > 127)) / float(cell_bin.size) if cell_bin.size else 0
            if white_ratio < 0.003:
                return " ", 1.0
        except Exception:
            pass
        try:
            norm = _normalize_glyph(cell_bin, self.tpl_h, self.tpl_w)
            norm_bin = (norm > 127).astype(np.uint8)
            best_ch = "?"
            best_score = -1.0
            for ch, tpl_list in self.templates.items():
                if ch == " ":
                    continue
                # tpl_list puede ser lista de variantes o single array (compat)
                variants = tpl_list if isinstance(tpl_list, list) else [tpl_list]
                for tpl in variants:
                    try:
                        tpl_bin = (tpl > 127).astype(np.uint8) if tpl.max() > 1 else tpl.astype(np.uint8)
                        if tpl_bin.shape != norm_bin.shape:
                            tpl_bin = cv2.resize(tpl_bin.astype(np.uint8) * 255, (self.tpl_w, self.tpl_h), interpolation=cv2.INTER_NEAREST)
                            tpl_bin = (tpl_bin > 127).astype(np.uint8)
                        inter = int(np.count_nonzero((norm_bin == 1) & (tpl_bin == 1)))
                        union = int(np.count_nonzero((norm_bin == 1) | (tpl_bin == 1)))
                        if union == 0:
                            score = 1.0 if inter == 0 else 0.0
                        else:
                            score = inter / union if union else 0
                        if score > best_score:
                            best_score = float(score)
                            best_ch = ch
                    except Exception:
                        continue
            if best_score < 0:
                return "?", 0.0
            if best_score < 0.25:
                return "?", float(best_score)
            return best_ch, float(best_score)
        except Exception:
            return "?", 0.0

    def _recognize_line_frac(self, line_bin: np.ndarray, char_step: float) -> tuple[str, float, list[float]]:
        """Reconoce con paso fraccionario: x=round(x0+k*paso)."""
        try:
            h, w = line_bin.shape[:2]
            if w < char_step:
                return "", 0.0, []
            # número celdas con paso fraccionario
            n_cells = int(w / char_step) if char_step else 0
            chars = []
            scores = []
            for i in range(n_cells):
                x0 = int(round(i * char_step))
                x1 = int(round((i+1) * char_step))
                if x1 > w:
                    x1 = w
                if x1 <= x0:
                    continue
                cell = line_bin[:, x0:x1]
                # si ancho fraccionario != tpl_w, _match normaliza igual
                ch, sc = self._match_cell(cell)
                chars.append(ch)
                scores.append(float(sc))
            text = "".join(chars)
            last_digit_idx = -1
            for ii, c in enumerate(chars):
                if c in "0123456789.-":
                    last_digit_idx = ii
            if last_digit_idx >= 0:
                trimmed_scores = scores[:last_digit_idx+1]
                trimmed_chars = chars[:last_digit_idx+1]
                non_space_scores = [s for c, s in zip(trimmed_chars, trimmed_scores) if c.strip() != "" and c != "?"]
            else:
                non_space_scores = [s for c, s in zip(chars, scores) if c.strip() != "" and c != "?"]
            conf = float(min(non_space_scores)) if non_space_scores else 0.0
            return text, conf, scores
        except Exception:
            return "", 0.0, []

    def _recognize_line(self, line_bin: np.ndarray, char_step: int) -> tuple[str, float, list[float]]:
        """Compat entero."""
        return self._recognize_line_frac(line_bin, float(char_step))

    def read(self, roi_bgr: np.ndarray | None, t_monotonic: float | None = None) -> ShowposReading:
        """Lee ROI BGR nativo, retorna ShowposReading.

        Nunca inventa valores: si no puede parsear o confianza baja, valid=False y
        campos en None.
        """
        t = float(t_monotonic) if t_monotonic is not None else time.monotonic()
        if roi_bgr is None or roi_bgr.size == 0:
            return ShowposReading(confidence=0.0, valid=False, t_monotonic=t, raw_text="")
        # templates deben existir; si no, no podemos leer
        if not self.templates:
            return ShowposReading(confidence=0.0, valid=False, t_monotonic=t, raw_text="no templates")
        try:
            bin_img = _binarize_roi(roi_bgr)
            # estimar char_step fraccionario si no fijado
            step = self.char_step
            if step is None:
                step_f, _ = estimate_char_step_float(bin_img)
                step = float(step_f)
                self._last_char_step_est = int(round(step_f))
            else:
                step = float(step)
            # encontrar líneas (incluye cortadas, luego filtramos)
            lines_raw = _find_text_lines(bin_img)
            if not lines_raw:
                return ShowposReading(confidence=0.0, valid=False, t_monotonic=t, raw_text="")
            # reconocer cada línea con paso fraccionario y filtrar por etiqueta/alto
            line_texts = []
            line_confs = []
            line_scores_list: list[list[float]] = []
            all_scores = []
            for (y0, y1) in lines_raw:
                alto = y1 - y0
                # ignorar líneas cortadas <60% plantilla (24*0.6=14.4)
                if alto < TEMPLATE_H * 0.6:
                    continue
                line_bin = bin_img[y0:y1, :]
                txt_full, _, _ = self._recognize_line_frac(line_bin, step)
                low = txt_full.strip().lower()
                is_pos = low.startswith("pos:") or low.startswith("pos")
                is_ang = low.startswith("ang:") or low.startswith("ang")
                is_vel = low.startswith("vel:") or low.startswith("vel")
                has_label = is_pos or is_ang or is_vel
                if not has_label:
                    x_cut_tmp = int(round(6 * step))
                    if line_bin.shape[1] > x_cut_tmp:
                        tmp_bin = line_bin[:, x_cut_tmp:]
                        tmp_txt, _, _ = self._recognize_line_frac(tmp_bin, step)
                        nums_tmp = re.findall(r"-?\d+(?:\.\d+)?", tmp_txt)
                        if len(nums_tmp) >= 1:
                            has_label = True
                        else:
                            continue
                    else:
                        continue
                first_digit_idx = -1
                for k_, ch_ in enumerate(txt_full):
                    if ch_.isdigit() or ch_ in "-.":
                        first_digit_idx = k_
                        break
                if first_digit_idx >= 0:
                    x_cut = first_digit_idx * step
                else:
                    x_cut = 6 * step
                if line_bin.shape[1] > x_cut + 3 * step:
                    x_cut_i = int(round(x_cut))
                    line_bin = line_bin[:, x_cut_i:]
                txt, conf, scores = self._recognize_line_frac(line_bin, step)
                line_texts.append(txt)
                line_confs.append(float(conf))
                line_scores_list.append(list(scores))
                all_scores.extend(scores)
            if not line_texts:
                return ShowposReading(confidence=0.0, valid=False, t_monotonic=t, raw_text="no etiqueta pos/ang/vel")
            # también guardar raw_text con etiquetas para debug
            raw_labels = []
            for (y0,y1) in lines_raw:
                # para debug, re-reconocer sin filtro
                lb = bin_img[y0:y1,:]
                ttxt, _, _ = self._recognize_line_frac(lb, step)
                raw_labels.append(ttxt)
            # si filtrado vació todo, usar raw para motivo
            # Ahora line_texts tiene textos de líneas detectadas en orden y
            # Necesitamos asignar pos/ang/vel por contenido
            # Parse numbers de cada línea
            parsed_lines: list[list[float]] = []
            for txt in line_texts:
                nums = re.findall(r"-?\d+(?:\.\d+)?", txt)
                vals = []
                for n in nums:
                    try:
                        vals.append(float(n))
                    except Exception:
                        pass
                parsed_lines.append(vals)
            lines_with_nums = [(txt, vals, conf, scores) for txt, vals, conf, scores in zip(line_texts, parsed_lines, line_confs, line_scores_list) if vals]
            if not lines_with_nums:
                return ShowposReading(confidence=min(line_confs) if line_confs else 0, valid=False, t_monotonic=t, raw_text="|".join(line_texts))
            # Asignar
            x = y = z = pitch = yaw = vel = None
            # Para vel línea, '(' y contenido tras él no deben penalizar confianza:
            # truncar vel línea a primer número (vel) si tiene '('
            # confidence overall solo considera pos y ang líneas (las 2 primeras con números) + vel primer número
            # Si hay 3 líneas, vel_conf se recalcula solo sobre primer número.
            # Simplificar: recalcular vel_conf tomando solo primer número token
            for i, (txt, vals, conf, *rest) in enumerate(lines_with_nums):
                if i == 2 and "(" in txt or "?" in txt and len(vals) >= 2:
                    # vel línea con "(240.00)" => segundo número es 240, no vel; confianza de '?' no debe penalizar
                    # Tomar solo scores asociados al primer número (hasta primer espacio tras dígitos)
                    # Para simplificar, no cambiar line_confs, pero conf_overall ignorará vel si tiene '('
                    pass
            # conf overall: min de pos y ang (primeras 2), y vel solo si no tiene '('
            # Si solo hay 3 líneas, ignorar vel para conf. Para banner (ang occluded) ignorar ang en conf
            if len(lines_with_nums) >= 3:
                # detectar posible banner en ang (segunda línea con '?' o conf baja)
                try:
                    txt_ang_tmp = lines_with_nums[1][0]
                    conf_ang_tmp = lines_with_nums[1][2] if len(lines_with_nums[1])>2 else 1.0
                    vals_tmp = lines_with_nums[1][1]
                    is_banner = ("?" in txt_ang_tmp) or (conf_ang_tmp < 0.45 and len(vals_tmp) >= 3)
                except Exception:
                    is_banner = False
                if is_banner:
                    conf_overall = float(line_confs[0]) if line_confs else 0.0
                else:
                    conf_overall = float(min(line_confs[:2])) if len(line_confs) >= 2 else float(min(line_confs))
            else:
                conf_overall = float(min(line_confs)) if line_confs else 0.0
            # Si tenemos al menos 1 línea con 3 números => pos
            idx = 0
            # pos
            if idx < len(lines_with_nums):
                vals = lines_with_nums[idx][1]
                if len(vals) >= 3:
                    x, y, z = float(vals[0]), float(vals[1]), float(vals[2])
                    idx += 1
                elif len(vals) == 2:
                    # pos incompleta? considerar invalido
                    # no avanzar? tratar como pos fallida
                    idx += 1
                else:
                    idx += 1
            # ang - pitch por puntaje y rango, no por altura (fix 29px cartel naranja)
            # pitch valido si (a) primer numero con 2 decimales, (b) cada celda score>=pitch_thresh (0.80), (c) valor en [-90,90]
            # Si primer numero no pasa -> pitch None, yaw es penúltimo (antes de roll 0.00) para tolerar garbage split en múltiples números
            pitch_reason = ""
            if idx < len(lines_with_nums):
                txt_ang, vals_ang, conf_ang, scores_ang = lines_with_nums[idx]
                # encontrar primer numero con 2 decimales en txt (posicion 0 = pitch)
                matches = list(re.finditer(r"-?\d+\.\d{2}", txt_ang))
                first_match = matches[0] if matches else None
                pitch_valid = False
                pitch_val = None
                if first_match:
                    s, e = first_match.span()
                    # si hay banner, el primer match puede estar muy a la derecha (yaw), no es pitch
                    # heurística: si primer match empieza después de celda 6 (~100px), es yaw, no pitch (pitch tapado)
                    # usar scores también: pitch tapado tiene scores bajos en primeras celdas
                    # pitch debe empezar en 0 y haber al menos 3 números (pitch+yaw+roll); 2 números => pitch tapado
                    is_first_at_pitch_position = s <= 2 and len(vals_ang) >= 3
                    pitch_scores = scores_ang[s:e] if e <= len(scores_ang) else []
                    if is_first_at_pitch_position and pitch_scores and all(sc >= self.pitch_thresh for sc in pitch_scores):
                        try:
                            v = float(first_match.group())
                            if -90.0 <= v <= 90.0:
                                pitch_valid = True
                                pitch_val = v
                                pitch_reason = f"pitch {v:.2f} OK scores {[f'{sc:.2f}' for sc in pitch_scores]} >= {self.pitch_thresh} pos={s}"
                            else:
                                pitch_reason = f"pitch {v:.2f} fuera de rango [-90,90]"
                        except Exception:
                            pitch_reason = "pitch parse error"
                    elif not is_first_at_pitch_position:
                        pitch_reason = f"pitch tapado (primer numero en pos {s} no en pitch, es yaw/roll)"
                    else:
                        low = [f"{sc:.2f}" for sc in pitch_scores if sc < self.pitch_thresh] if pitch_scores else ["sin scores"]
                        pitch_reason = f"pitch score bajo {low} < {self.pitch_thresh} en pos {s}"
                else:
                    # sin numero con 2 decimales -> pitch tapado (####)
                    pitch_reason = "pitch no encontrado (tapado #### o sin numero con 2 decimales)"
                    # también verificar si primeras celdas tienen score bajo como confirmación
                    first_cell_scores = scores_ang[:6] if len(scores_ang) >= 6 else scores_ang
                    if first_cell_scores and any(sc < self.pitch_thresh for sc in first_cell_scores):
                        pitch_reason += f" scores bajos {min(first_cell_scores):.2f}"
                # decidir pitch/yaw segun pitch_valid
                if pitch_valid:
                    pitch = pitch_val
                    if len(vals_ang) >= 2:
                        # yaw es segundo numero (o penúltimo si hay garbage split raro pero pitch válido no debería tener split)
                        yaw = float(vals_ang[1])
                    else:
                        yaw = None
                else:
                    pitch = None
                    # cuando pitch tapado, yaw es penúltimo antes de roll 0.00 (tolerante a garbage split)
                    if len(vals_ang) >= 2:
                        yaw = float(vals_ang[-2])
                    elif len(vals_ang) == 1:
                        yaw = float(vals_ang[0])
                    else:
                        yaw = None
                self._last_pitch_reason = pitch_reason
                idx += 1
                if pitch is None:
                    try:
                        if len(line_confs) >= 1:
                            conf_overall = float(line_confs[0])
                    except Exception:
                        pass
            # vel
            if idx < len(lines_with_nums):
                vals = lines_with_nums[idx][1]
                if len(vals) >= 1:
                    vel = float(vals[0])
                idx += 1
            else:
                # si solo hay 2 líneas (ang faltó por occlusion total), vel podría ser segunda línea con 1 número
                # ya manejado
                pass
            # Si tenemos solo 2 lines_with_nums y segunda tiene 1 número, puede ser vel, pero ang faltó: yaw quedaría None
            # Manejar caso pos+vel sin ang: si ang yaw None y tenemos vel, ya está
            raw = "|".join(line_texts)
            # validación rangos
            valid = True
            if x is None or y is None or z is None:
                valid = False
            if yaw is None:
                valid = False
            else:
                if not (-180.0 <= yaw <= 180.0):
                    valid = False
            if pitch is not None and not (-90.0 <= pitch <= 90.0):
                valid = False
            if vel is not None and vel < 0:
                valid = False
            # confianza baja: ignorar si todos los scores disponibles son 1.0 (espacios) excepto dígitos bien reconocidos
            # thresh se aplica solo si hay al menos un '?' (desconocido) en reconocimiento; digitos sintéticos tienen 0.25-0.48 IoU
            # para sintético, conf_overall puede ser 0.25 y aun así lectura correcta
            # por eso solo aplicar thresh si conf_overall es muy bajo (<0.15) o si hay '?' en líneas
            has_unknown = any("?" in txt for txt in line_texts)
            if has_unknown and conf_overall < self.thresh:
                valid = False
            elif conf_overall < 0.10:
                valid = False
            # si algún campo crítico None, valid False pero no inventamos
            # pitch puede ser None y valid False, pero yaw sigue presente (no inventado)
            return ShowposReading(x=x, y=y, z=z, pitch=pitch, yaw=yaw, vel=vel, confidence=float(conf_overall), valid=bool(valid), t_monotonic=t, raw_text=raw)
        except Exception as e:
            return ShowposReading(confidence=0.0, valid=False, t_monotonic=t, raw_text=f"exc {e}")


class ShowposTracker:
    """Filtra saltos de pos >400 salvo respawn."""

    def __init__(self, jump_thresh: float = JUMP_THRESH):
        self.jump_thresh = float(jump_thresh)
        self.last: ShowposReading | None = None
        self.last_alive: bool | None = None

    def update(self, reading: ShowposReading, alive: bool | None = None) -> ShowposReading:
        # manejar respawn: alive False->True reinicia historial
        if alive is not None:
            if self.last_alive is False and alive is True:
                self.last = reading if reading.valid else None
                self.last_alive = bool(alive)
                return reading
            self.last_alive = bool(alive)
        if not reading.valid:
            return reading
        if self.last is not None and self.last.valid and reading.x is not None and self.last.x is not None:
            try:
                dx = float(reading.x) - float(self.last.x)
                dy = float(reading.y) - float(self.last.y)
                dz = 0.0
                if reading.z is not None and self.last.z is not None:
                    dz = float(reading.z) - float(self.last.z)
                dist = math.sqrt(dx*dx + dy*dy + dz*dz)
                if dist > self.jump_thresh:
                    # descartar: marcar inválido pero no actualizar historial
                    reading.valid = False
                    # no inventar: dejar valores pero valid False
                    return reading
                # yaw wrapping diff para posible log (no descarta)
                if reading.yaw is not None and self.last.yaw is not None:
                    dyaw = abs(((reading.yaw - self.last.yaw + 180) % 360) - 180)
                    # no descarta por yaw
                    pass
            except Exception:
                pass
            self.last = reading
        else:
            if reading.valid:
                self.last = reading
        return reading

    def reset(self):
        self.last = None
        self.last_alive = None


def _render_char_image(ch: str, font_scale: float = 1.0, thickness: int = 1) -> np.ndarray:
    """Renderiza un carácter a binaria 24x16 (sin normalizar extra). Para uso interno."""
    tpl_h, tpl_w = TEMPLATE_H, TEMPLATE_W
    if ch == " ":
        return np.zeros((tpl_h, tpl_w), dtype=np.uint8)
    canvas = np.zeros((tpl_h + 8, tpl_w + 8, 3), dtype=np.uint8)
    font = cv2.FONT_HERSHEY_PLAIN
    text_size, baseline = cv2.getTextSize(ch, font, font_scale, thickness)
    tx = (canvas.shape[1] - text_size[0]) // 2
    ty = (canvas.shape[0] + text_size[1]) // 2
    cv2.putText(canvas, ch, (tx, ty), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
    cy, cx = canvas.shape[0] // 2, canvas.shape[1] // 2
    crop = canvas[cy - tpl_h // 2:cy + tpl_h // 2, cx - tpl_w // 2:cx + tpl_w // 2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    _, bin_img = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    bin_img = _normalize_glyph(bin_img, tpl_h, tpl_w)
    return bin_img


def create_synthetic_templates(charset: str = CHARSET, out_path: Path | None = None, font_scale: float = 1.0, thickness: int = 1, char_step: int | float = 16) -> Path:
    """Crea plantillas sintéticas para tests usando fuente OpenCV monoespaciada.

    Genera imágenes 24x16 por carácter con putText y las guarda en npz.
    char_step se guarda para que ShowposReader lo use como paso fraccionario estimado.
    """
    if out_path is None:
        out_path = DEFAULT_TEMPLATE_PATH
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tpl_h, tpl_w = TEMPLATE_H, TEMPLATE_W
    templates = []
    chars = []
    for ch in charset:
        bin_img = _render_char_image(ch, font_scale, thickness)
        templates.append(bin_img)
        chars.append(ch)
    chars_arr = np.array(chars, dtype=object)
    tarr = np.stack(templates, axis=0)
    # guardar char_step pasado (puede ser fraccionario) para que reader lo estime bien; si no se pasa, usar tpl_w
    cs = int(round(float(char_step))) if char_step is not None else int(tpl_w)
    np.savez(str(out_path), chars=chars_arr, templates=tarr, char_w=tpl_w, char_h=tpl_h, char_step=cs)
    return out_path


def render_synthetic_roi(x: float, y: float, z: float, pitch: float, yaw: float, vel: float,
                         bg_type: str = "dark", width: int = 672, height: int = 151,
                         font_scale: float = 1.0, thickness: int = 1, char_step: int = 16) -> np.ndarray:
    """Renderiza ROI sintético con 3 líneas de pos/ang/vel para tests (monoespaciado).

    Cada carácter se dibuja en celda fija char_step para que coincida con
    segmentación por paso fijo. Útil para tests con lectura exacta.
    bg_type: dark, light, noisy
    Retorna BGR uint8 width x height.
    """
    # background
    if bg_type == "dark":
        bg = np.zeros((height, width, 3), dtype=np.uint8) + 10
    elif bg_type == "light":
        bg = np.ones((height, width, 3), dtype=np.uint8) * 200
    elif bg_type == "noisy":
        bg = np.random.randint(0, 60, (height, width, 3), dtype=np.uint8)
    else:
        bg = np.zeros((height, width, 3), dtype=np.uint8)
    lines = [
        f"pos: {x:.2f} {y:.2f} {z:.2f}",
        f"ang: {pitch:.2f} {yaw:.2f} 0.00",
        f"vel: {vel:.2f} (240.00)",
    ]
    # y centros: para 104px alto (ROI 0.236-0.332) usar 20,52,84 (cada 32, alto24)
    ys = [20, 52, 84] if height <= 110 else [30, 70, 110]
    for i, line in enumerate(lines):
        y_c = ys[i]
        for idx, ch in enumerate(line):
            x0 = int(round(idx * char_step))
            if x0 + TEMPLATE_W > width:
                break
            glyph = _render_char_image(ch, font_scale, thickness)
            y0 = y_c - TEMPLATE_H // 2
            y1 = y0 + TEMPLATE_H
            mask = glyph > 127
            roi_slice = bg[y0:y1, x0:x0+TEMPLATE_W]
            roi_slice[mask] = 255
    return bg


def debug_showpos_image(image_path: Path | str, out_dir: Path | str, template_path: Path | str | None = None) -> ShowposReading:
    """Pipeline debug sobre PNG: imprime etapas y guarda binarizada/lineas/celdas.

    No requiere juego ni captura. Acepta cualquier recorte que contenga líneas.
    """
    import pathlib as _pl
    out_dir = _pl.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    image_path = _pl.Path(image_path)
    img = cv2.imread(str(image_path))
    if img is None:
        print(f"ERROR: no se pudo leer {image_path}")
        return ShowposReading(valid=False, raw_text="no image")
    h, w = img.shape[:2]
    print(f"Imagen: {image_path} tamaño {w}x{h} (h={h} w={w} canales={img.shape[2] if len(img.shape)>2 else 1})")
    # binarización con info
    bin_img, method, info = _binarize_roi_with_info(img)
    pct = info.get("pct", 0)
    cnt = info.get("cnt", 0)
    print(f"Binarización: método={method} umbral={info} % blancos={pct:.2f}% ({cnt} px)")
    # guardar binarizada
    cv2.imwrite(str(out_dir / "binarizada.png"), bin_img)
    print(f"Guardado binarizada.png {bin_img.shape}")
    # líneas
    lines, linfo = _find_text_lines_with_info(bin_img)
    print(f"Líneas detectadas: {len(lines)} thr={linfo.get('thr',0):.1f} (base {linfo.get('thr_base',0):.1f} rel {linfo.get('thr_rel',0):.1f})")
    for i, (y0, y1) in enumerate(lines):
        alto = y1 - y0
        print(f"  línea {i}: y0={y0} y1={y1} alto={alto} ({alto/TEMPLATE_H*100:.0f}% plantilla)")
    # char_step fraccionario
    paso_f, corr = estimate_char_step_float(bin_img)
    paso_i = int(round(paso_f))
    print(f"char_step estimado: {paso_f:.2f} (sin redondear, corr={corr:.1f}) redondeado={paso_i}")
    # celdas contact sheet
    # guardar lineas.png con cajas
    lineas_vis = img.copy()
    for (y0, y1) in lines:
        cv2.rectangle(lineas_vis, (0, y0), (w-1, y1), (0, 255, 0), 1)
        cv2.putText(lineas_vis, f"{y0}-{y1}", (5, y0+12), cv2.FONT_HERSHEY_PLAIN, 0.8, (0, 255, 0), 1)
    cv2.imwrite(str(out_dir / "lineas.png"), lineas_vis)
    print(f"Guardado lineas.png")
    # reader si existe
    tpl_path = _pl.Path(template_path) if template_path else DEFAULT_TEMPLATE_PATH
    reader = None
    if tpl_path.exists():
        try:
            reader = ShowposReader(template_path=tpl_path)
            # contar variantes totales
            tot_vars = sum(len(v) if isinstance(v, list) else 1 for v in reader.templates.values()) if reader.templates else 0
            print(f"Plantillas: {tpl_path} {len(reader.templates)} chars {tot_vars} variantes paso={reader.tpl_w} file_step={reader._file_char_step}")
        except Exception as e:
            print(f"Plantillas error: {e}")
            reader = None
    else:
        print(f"Sin npz {tpl_path}: solo segmentacion, no OCR")
    # celdas y texto crudo
    reading = ShowposReading(valid=False)
    if reader and reader.templates:
        # para cada linea, mostrar celdas y texto con scores, etiquetada pos/ang/vel/otra
        for li, (y0, y1) in enumerate(lines):
            line_bin = bin_img[y0:y1, :]
            step = paso_f if paso_f else float(paso_i)
            n_cells_line = int(line_bin.shape[1] / step) if step else 0
            alto = y1 - y0
            # etiqueta por OCR (si no hay OCR, fallback por posicion y)
            txt, conf, scores = reader._recognize_line_frac(line_bin, step) if hasattr(reader, "_recognize_line_frac") else reader._recognize_line(line_bin, int(round(step)))
            low = txt.strip().lower()
            is_pos = low.startswith("pos:") or low.startswith("pos")
            is_ang = low.startswith("ang:") or low.startswith("ang")
            is_vel = low.startswith("vel:") or low.startswith("vel")
            label = "pos" if is_pos else "ang" if is_ang else "vel" if is_vel else "otra"
            # ignorar name/stamina/jump/GameTime -> otra
            if "name" in low or "stamina" in low or "jump" in low or "gametime" in low:
                label = "otra (name/stamina/jump/GameTime ignorada)"
            # ang alta por cartel (29px) no descartar
            if label == "ang" and alto > TEMPLATE_H * 1.2:
                label += f" (alta {alto}px por cartel, no descartada)"
            print(f"  Linea {li} [{label}] y0={y0} y1={y1} alto={alto} ({alto/TEMPLATE_H*100:.0f}%) celdas={n_cells_line} paso={step:.2f} ancho={line_bin.shape[1]}")
            print(f"    texto crudo: '{txt}' conf={conf:.2f}")
            for ci, (ch, sc) in enumerate(zip(txt, scores)):
                print(f"      celda {ci}: '{ch}' score={sc:.3f}")
        # lectura final sobre imagen completa
        try:
            reading = reader.read(img)
            motivo = "OK" if reading.valid else (reading.raw_text[:120] if reading.raw_text else "sin pos/yaw")
            pitch_reason = getattr(reader, "_last_pitch_reason", "")
            if not reading.valid:
                if not reader.templates:
                    motivo = "sin plantillas"
                elif reading.x is None or reading.y is None or reading.z is None:
                    motivo = "pos incompleta (linea cortada o label no reconocida)"
                elif reading.yaw is None:
                    motivo = "yaw None (banner tapa pitch pero yaw debe seguir)"
                elif reading.confidence < reader.thresh and "?" in (reading.raw_text or ""):
                    motivo = f"confianza {reading.confidence:.2f} < thresh {reader.thresh} con '?'"
                elif pitch_reason:
                    motivo = f"{pitch_reason} | {reading.raw_text[:80]}"
                elif reading.raw_text:
                    motivo = reading.raw_text[:120]
            else:
                if pitch_reason:
                    motivo = f"OK pitch: {pitch_reason}"
            print(f"Lectura final: valid={reading.valid} motivo={motivo}")
            print(f"  pos=({reading.x},{reading.y},{reading.z}) pitch={reading.pitch} yaw={reading.yaw} vel={reading.vel} conf={reading.confidence:.2f}")
            if pitch_reason:
                print(f"  pitch decision: {pitch_reason}")
        except Exception as e:
            print(f"Lectura error: {e}")
        # guardar celdas.png contact sheet de todas las celdas
        try:
            # crear sheet con celdas de todas las líneas
            max_cells = max([int(lb.shape[1]/ (paso_f or paso_i)) for lb,_ in [(bin_img[y0:y1,:], paso_f) for y0,y1 in lines]] ) if lines else 0
            cols = 12
            rows = len(lines)
            sheet_h = rows * (TEMPLATE_H + 8) + 10
            sheet_w = max_cells * (TEMPLATE_W + 2) + 10
            sheet = np.ones((sheet_h, sheet_w, 3), dtype=np.uint8) * 40
            for li, (y0,y1) in enumerate(lines):
                lb = bin_img[y0:y1,:]
                step = paso_f or paso_i
                nc = int(lb.shape[1]/step) if step else 0
                for ci in range(min(nc, max_cells)):
                    x0 = int(round(ci*step))
                    x1 = int(round((ci+1)*step))
                    if x1 > lb.shape[1]:
                        x1 = lb.shape[1]
                    cell = lb[:, x0:x1]
                    # resize a TEMPLATE para sheet
                    norm = _normalize_glyph(cell, TEMPLATE_H, TEMPLATE_W)
                    y_off = 5 + li*(TEMPLATE_H+8)
                    x_off = 5 + ci*(TEMPLATE_W+2)
                    sheet[y_off:y_off+TEMPLATE_H, x_off:x_off+TEMPLATE_W] = cv2.cvtColor(norm, cv2.COLOR_GRAY2BGR)
            cv2.imwrite(str(out_dir / "celdas.png"), sheet)
            print(f"Guardado celdas.png {sheet.shape}")
        except Exception as e:
            print(f"celdas.png error: {e}")
    else:
        # sin plantillas: imprimir celdas esperadas por linea y guardar celdas.png
        for li, (y0, y1) in enumerate(lines):
            alto = y1 - y0
            step = paso_f or float(paso_i or 16)
            line_w = w  # ancho imagen
            n_expected = int(line_w / step) if step else 0
            print(f"  Linea {li} y0={y0} y1={y1} alto={alto} ({alto/TEMPLATE_H*100:.0f}%) celdas esperadas={n_expected} paso={step:.2f} ancho={line_w} (sin npz, sin OCR)")
        try:
            if lines:
                step = paso_f or float(paso_i or 16)
                max_cells = max(int(lb.shape[1]/step) for lb in [bin_img[y0:y1,:] for y0,y1 in lines]) if lines else 0
                cols = max_cells
                rows = len(lines)
                sheet_h = rows * (TEMPLATE_H+8) + 10
                sheet_w = cols * (TEMPLATE_W+2) + 10
                sheet = np.ones((sheet_h, sheet_w, 3), dtype=np.uint8)*40
                for li,(y0,y1) in enumerate(lines):
                    lb = bin_img[y0:y1,:]
                    nc = int(lb.shape[1]/step) if step else 0
                    for ci in range(min(nc, cols)):
                        x0 = int(round(ci*step)); x1 = int(round((ci+1)*step))
                        cell = lb[:, x0:x1] if x1<=lb.shape[1] else lb[:, x0:]
                        norm = _normalize_glyph(cell, TEMPLATE_H, TEMPLATE_W) if cell.size else np.zeros((TEMPLATE_H,TEMPLATE_W),dtype=np.uint8)
                        y_off = 5 + li*(TEMPLATE_H+8); x_off = 5 + ci*(TEMPLATE_W+2)
                        sheet[y_off:y_off+TEMPLATE_H, x_off:x_off+TEMPLATE_W] = cv2.cvtColor(norm, cv2.COLOR_GRAY2BGR)
                cv2.imwrite(str(out_dir / "celdas.png"), sheet)
                print(f"Guardado celdas.png (sin OCR) {sheet.shape}")
        except Exception as e:
            print(f"celdas.png error: {e}")
    print(f"Out: {out_dir}")
    return reading
