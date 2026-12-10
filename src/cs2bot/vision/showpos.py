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
CONF_THRESH = 0.80  # mínimo para considerar celda válida (A5: honesta, default 0.80)
STRICT_NUM_RE = re.compile(r"^-?\d+\.\d{2}$")
JUMP_THRESH = 400.0  # unidades pos (compat, usar ShowposConfig max_jump_speed*dt+margin)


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
    """Binariza ROI a 0/255 con método robusto a color y fondo claro (A5).

    Estrategia (A5):
    - Canal mínimo min(R,G,B) + umbral para que cartel celeste (alta B, baja R) y
      naranja (alta R, baja B) no pasen como blanco. Texto showpos es blanco puro
      (R~G~B~255), min alto; carteles tienen min bajo.
    - Umbral adaptativo local cuando fondo es claro (blanco >25% con umbral global).
    Retorna (bin, método, detalle).
    """
    if bgr is None or bgr.size == 0:
        return np.zeros((10, 10), dtype=np.uint8), "vacía", {"pct": 0}
    h, w = bgr.shape[:2]
    total = h * w
    # 1) canal mínimo min(R,G,B) >=200 + brillo medio >=180 => blanco puro (no celeste/naranja)
    try:
        minc = np.min(bgr, axis=2)
        mean = np.mean(bgr, axis=2)
        white_mask = (minc >= 200) & (mean >= 180)
        cnt = int(np.count_nonzero(white_mask))
        pct = cnt / total * 100 if total else 0
        # si fondo claro >25%, no usar global (pasar a adaptativo)
        if 0.002 * total < cnt < 0.25 * total:
            return (white_mask.astype(np.uint8) * 255), "min_channel_200", {"minc_min": 200, "mean_min": 180, "pct": pct, "cnt": cnt}
        # si pct >25%, fondo claro: usar adaptativo local
        if pct >= 25.0:
            raise ValueError("fondo claro, usar adaptativo")
    except ValueError:
        pass
    except Exception:
        pass
    # 2) adaptativo sobre minc para fondo claro
    try:
        minc_gray = np.min(bgr, axis=2).astype(np.uint8)
        thr = cv2.adaptiveThreshold(minc_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY, 31, -5)
        cnt2 = int(np.count_nonzero(thr > 127))
        pct2 = cnt2 / total * 100 if total else 0
        return thr, "adaptativo_minc_31_C-5", {"pct": pct2, "cnt": cnt2}
    except Exception:
        pass
    try:
        minc_gray = np.min(bgr, axis=2).astype(np.uint8)
        _, thr = cv2.threshold(minc_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        cnt3 = int(np.count_nonzero(thr > 127))
        pct3 = cnt3 / total * 100 if total else 0
        return thr, "otsu_minc", {"pct": pct3, "cnt": cnt3}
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


def _strict_number_valid(token: str, scores_slice: list[float], thresh: float) -> tuple[bool, str]:
    """Valida token contra STRICT_NUM_RE y scores >= thresh, sin reconstruir."""
    if not token:
        return False, "token vacío"
    if "?" in token:
        return False, f"'?' en token '{token}'"
    if not STRICT_NUM_RE.match(token):
        return False, f"formato inválido '{token}' no es -?\\d+\\.\\d{{2}}"
    if not scores_slice:
        return False, "sin scores"
    if any(s < thresh for s in scores_slice):
        low = [f"{s:.2f}" for s in scores_slice if s < thresh]
        return False, f"score bajo {low} < {thresh} en '{token}'"
    return True, "OK"


def _check_sign_cell(token: str, s: int, txt: str, scores: list[float], thresh: float) -> tuple[bool, str]:
    """Verifica celda de signo: si token lleva '-', ya validado; si no, verifica celda previa no ambigua."""
    # signo forma parte del token; si token es positivo, la celda anterior (si existe) no debe ser ambigua
    if token.startswith("-"):
        # signo ya incluido en scores, ningún check extra
        return True, ""
    if s > 0:
        prev_ch = txt[s-1] if s-1 < len(txt) else " "
        prev_sc = scores[s-1] if s-1 < len(scores) else 1.0
        # si hay tinta ambigua en celda previa (no espacio claro), podría ser '-' perdido
        if prev_ch == "?" or (prev_ch.strip() != "" and prev_sc < thresh):
            return False, f"celda signo ambigua prev_ch='{prev_ch}' score={prev_sc:.2f} < {thresh}"
        if prev_ch == "-" and prev_sc < thresh:
            return False, f"signo '-' con score bajo {prev_sc:.2f}"
    return True, ""


class ShowposReader:
    """Lector principal."""

    def __init__(self, template_path: Path | str | None = None, char_step: int | float | None = None, thresh: float = CONF_THRESH, pitch_thresh: float = 0.80, score_thresh: float | None = None):
        self.template_path = Path(template_path) if template_path else DEFAULT_TEMPLATE_PATH
        self.char_step = char_step
        self._file_char_step: int | float | None = None
        # A5: thresh honesto 0.80; pitch_thresh separado para compat pero por defecto igual
        self.thresh = float(score_thresh if score_thresh is not None else thresh)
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
                # A5: no recortar, usar txt_full directo para parser estricto (con etiqueta)
                txt, conf, scores = txt_full, 0.0, []
                # recalcular conf honesta como min de scores no-espacio (para compat)
                try:
                    # scores de txt_full ya vienen de _recognize_line_frac arriba? necesitamos recapturar
                    # txt_full se obtuvo, pero scores no; rehacer para tener scores
                    txt, conf, scores = self._recognize_line_frac(line_bin, step)
                except Exception:
                    txt, conf, scores = txt_full, 0.0, []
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
            # A5 PARSER ESTRICTO: cada número debe ser -?\d+\.\d{2} con scores >= thresh, sin '?' ni reconstrucción
            # Si no hay 3 líneas detectadas, sin lectura
            if len(line_texts) < 3:
                return ShowposReading(confidence=0.0, valid=False, t_monotonic=t, raw_text="sin lectura (solo %d líneas)" % len(line_texts))
            # Helper para extraer tokens con spans y validar
            def _extract_tokens(txt: str, scores: list[float]):
                toks = []
                for m in re.finditer(r"\S+", txt):
                    tok = m.group()
                    s, e = m.span()
                    sc = scores[s:e] if e <= len(scores) else []
                    toks.append((tok, s, e, sc))
                return toks

            # Inicializar campos y debug info
            x = y = z = pitch = yaw = vel = None
            field_debug: dict = {}
            all_field_mins: list[float] = []

            # ---- POS (línea 0) ----
            pos_reasons = []
            if len(line_texts) >= 1:
                txt0 = line_texts[0]
                sc0 = line_scores_list[0] if len(line_scores_list) > 0 else []
                toks0 = _extract_tokens(txt0, sc0)
                # filtrar tokens que son números candidatos (deben ser 3)
                # Si línea fue recortada, toks0 ya son números sin label
                num_toks0 = [t for t in toks0 if t[0] not in ("pos:", "pos", "vel:", "vel", "ang:", "ang")]
                # pero si recorte quitó label, todos son números; si no, primero es label
                if toks0 and toks0[0][0].lower().startswith("pos"):
                    num_toks0 = toks0[1:]
                if len(num_toks0) < 3:
                    pos_reasons.append(f"pos espera 3 números, hay {len(num_toks0)} toks={toks0}")
                else:
                    for idx_f, name in enumerate(["x", "y", "z"]):
                        tok, s, e, sc = num_toks0[idx_f]
                        ok, reason = _strict_number_valid(tok, sc, self.thresh)
                        if ok:
                            ok2, reason2 = _check_sign_cell(tok, s, txt0, sc0, self.thresh)
                            if not ok2:
                                ok = False
                                reason = reason2
                        if ok:
                            val = float(tok)
                            if name == "x":
                                x = val
                            elif name == "y":
                                y = val
                            elif name == "z":
                                z = val
                            mn = float(min(sc)) if sc else 0.0
                            all_field_mins.append(mn)
                            field_debug[name] = {"raw": tok, "val": val, "min_score": mn, "reason": "OK"}
                        else:
                            field_debug[name] = {"raw": tok, "val": None, "min_score": float(min(sc)) if sc else 0.0, "reason": reason}
                            pos_reasons.append(f"{name} '{tok}' rechazado: {reason}")
            # pos válida solo si x,y,z los tres válidos
            if x is None or y is None or z is None:
                # marcar pos como no válida, no asignar parcial
                if pos_reasons:
                    field_debug["pos_reason"] = "; ".join(pos_reasons)

            # ---- ANG (línea 1): pitch, yaw, roll(ignorado) ----
            pitch_reason = ""
            yaw_reason = ""
            if len(line_texts) >= 2:
                txt1 = line_texts[1]
                sc1 = line_scores_list[1] if len(line_scores_list) > 1 else []
                toks1 = _extract_tokens(txt1, sc1)
                if toks1 and toks1[0][0].lower().startswith("ang"):
                    toks1 = toks1[1:]
                # ang debe tener al menos 2 números (pitch y yaw), ideal 3 con roll
                if len(toks1) < 2:
                    pitch_reason = f"ang espera >=2 números, hay {len(toks1)}"
                    yaw_reason = pitch_reason
                    field_debug["pitch"] = {"raw": txt1, "val": None, "min_score": 0.0, "reason": pitch_reason}
                    field_debug["yaw"] = {"raw": txt1, "val": None, "min_score": 0.0, "reason": yaw_reason}
                else:
                    # Detectar pitch tapado por gap: si primer número empieza lejos (>8), es yaw, no pitch
                    # "ang: 10.50 45.00" -> pitch en s≈5, "ang:       45.00 0.00" -> yaw en s≈12
                    tok_p, s_p, e_p, sc_p = toks1[0]
                    pitch_missing_by_gap = s_p > 8 and len(toks1) == 2
                    if pitch_missing_by_gap:
                        ok_p, reason_p = False, f"pitch tapado gap s={s_p} >8, token '{tok_p}' es yaw"
                        pitch = None
                        field_debug["pitch"] = {"raw": tok_p, "val": None, "min_score": float(min(sc_p)) if sc_p else 0.0, "reason": reason_p}
                        pitch_reason = reason_p
                    else:
                        ok_p, reason_p = _strict_number_valid(tok_p, sc_p, self.thresh)
                        if ok_p:
                            ok2, reason2 = _check_sign_cell(tok_p, s_p, txt1, sc1, self.thresh)
                            if not ok2:
                                ok_p = False
                                reason_p = reason2
                        if ok_p:
                            v = float(tok_p)
                            pitch = v
                            mn_p = float(min(sc_p)) if sc_p else 0.0
                            all_field_mins.append(mn_p)
                            field_debug["pitch"] = {"raw": tok_p, "val": v, "min_score": mn_p, "reason": "OK"}
                            pitch_reason = f"pitch {v:.2f} OK min_score {mn_p:.2f}"
                        else:
                            field_debug["pitch"] = {"raw": tok_p, "val": None, "min_score": float(min(sc_p)) if sc_p else 0.0, "reason": reason_p}
                            pitch_reason = f"pitch '{tok_p}' rechazado: {reason_p}"
                            pitch = None
                    yaw_idx = 1
                    if pitch is None:
                        # si pitch None por gap o por score, yaw es primer token si solo hay 2, sino segundo
                        if pitch_missing_by_gap:
                            yaw_idx = 0
                        else:
                            yaw_idx = 0 if len(toks1) == 2 else 1
                    if yaw_idx < len(toks1):
                        tok_y, s_y, e_y, sc_y = toks1[yaw_idx]
                        ok_y, reason_y = _strict_number_valid(tok_y, sc_y, self.thresh)
                        if ok_y:
                            ok2, reason2 = _check_sign_cell(tok_y, s_y, txt1, sc1, self.thresh)
                            if not ok2:
                                ok_y = False
                                reason_y = reason2
                        if ok_y:
                            v_y = float(tok_y)
                            yaw = v_y
                            mn_y = float(min(sc_y)) if sc_y else 0.0
                            all_field_mins.append(mn_y)
                            field_debug["yaw"] = {"raw": tok_y, "val": v_y, "min_score": mn_y, "reason": "OK"}
                            yaw_reason = f"yaw {v_y:.2f} OK"
                        else:
                            field_debug["yaw"] = {"raw": tok_y, "val": None, "min_score": float(min(sc_y)) if sc_y else 0.0, "reason": reason_y}
                            yaw_reason = f"yaw '{tok_y}' rechazado: {reason_y}"
                            yaw = None
                    else:
                        field_debug["yaw"] = {"raw": "", "val": None, "min_score": 0.0, "reason": "sin token yaw"}
                        yaw_reason = "sin token yaw"
                self._last_pitch_reason = pitch_reason if pitch is None else f"OK {pitch_reason}"
            # ---- VEL (línea 2) ----
            vel_reason = ""
            if len(line_texts) >= 3:
                txt2 = line_texts[2]
                sc2 = line_scores_list[2] if len(line_scores_list) > 2 else []
                toks2 = _extract_tokens(txt2, sc2)
                if toks2 and toks2[0][0].lower().startswith("vel"):
                    toks2 = toks2[1:]
                if not toks2:
                    vel_reason = "vel sin tokens"
                    field_debug["vel"] = {"raw": txt2, "val": None, "min_score": 0.0, "reason": vel_reason}
                else:
                    tok_v, s_v, e_v, sc_v = toks2[0]
                    # ignorar '(' contenido: token vel es primero antes de '('; si token contiene '(', recortar
                    if "(" in tok_v:
                        tok_v = tok_v.split("(")[0]
                        # ajustar scores slice truncado
                        e_v = s_v + len(tok_v)
                        sc_v = sc2[s_v:e_v] if e_v <= len(sc2) else sc_v
                    ok_v, reason_v = _strict_number_valid(tok_v, sc_v, self.thresh)
                    if ok_v:
                        ok2, reason2 = _check_sign_cell(tok_v, s_v, txt2, sc2, self.thresh)
                        if not ok2:
                            ok_v = False
                            reason_v = reason2
                    if ok_v:
                        v_v = float(tok_v)
                        vel = v_v
                        mn_v = float(min(sc_v)) if sc_v else 0.0
                        all_field_mins.append(mn_v)
                        field_debug["vel"] = {"raw": tok_v, "val": v_v, "min_score": mn_v, "reason": "OK"}
                        vel_reason = f"vel {v_v:.2f} OK"
                    else:
                        field_debug["vel"] = {"raw": tok_v, "val": None, "min_score": float(min(sc_v)) if sc_v else 0.0, "reason": reason_v}
                        vel_reason = f"vel '{tok_v}' rechazado: {reason_v}"
                        vel = None

            # Guardar debug para showpos-debug
            self._last_field_debug = field_debug
            self._last_pitch_reason = pitch_reason

            raw = "|".join(line_texts)
            # CONFIANZA HONESTA: mínimo de scores usados, no promedio
            conf_overall = float(min(all_field_mins)) if all_field_mins else 0.0
            # PLAUSIBILIDAD rangos (configurables, default A5)
            # Leer rangos de config si existen, sino defaults A5
            try:
                # intentar leer de ShowposConfig si fue pasado (no tenemos cfg aquí, usar defaults)
                x_range = [-2400.0, 1900.0]
                y_range = [-1300.0, 3300.0]
                z_range = [-300.0, 400.0]
                p_range = [-90.0, 90.0]
                y_range_yaw = [-180.0, 180.0]
                v_range = [0.0, 350.0]
                # si ShowposReader fue creado con config, podríamos tener atributos extra; por ahora defaults A5
            except Exception:
                x_range, y_range, z_range, p_range, y_range_yaw, v_range = [-2400,1900], [-1300,3300], [-300,400], [-90,90], [-180,180], [0,350]

            valid = True
            reasons_invalid = []
            if x is None or y is None or z is None:
                valid = False
                reasons_invalid.append("pos incompleta (requiere x,y,z válidos)")
            else:
                if not (x_range[0] <= x <= x_range[1]):
                    valid = False
                    reasons_invalid.append(f"x {x:.2f} fuera de rango {x_range}")
                if not (y_range[0] <= y <= y_range[1]):
                    valid = False
                    reasons_invalid.append(f"y {y:.2f} fuera de rango {y_range}")
                if not (z_range[0] <= z <= z_range[1]):
                    valid = False
                    reasons_invalid.append(f"z {z:.2f} fuera de rango {z_range}")
            if yaw is None:
                valid = False
                reasons_invalid.append("yaw None")
            else:
                if not (y_range_yaw[0] <= yaw <= y_range_yaw[1]):
                    valid = False
                    reasons_invalid.append(f"yaw {yaw:.2f} fuera de rango {y_range_yaw}")
            if pitch is not None and not (p_range[0] <= pitch <= p_range[1]):
                valid = False
                reasons_invalid.append(f"pitch {pitch:.2f} fuera de rango {p_range}")
            if vel is not None:
                if not (v_range[0] <= vel <= v_range[1]):
                    valid = False
                    reasons_invalid.append(f"vel {vel:.2f} fuera de rango {v_range}")
            # confianza honesta: si algún campo usado tiene min_score < thresh, valid=False
            if all_field_mins and min(all_field_mins) < self.thresh:
                valid = False
                reasons_invalid.append(f"confianza honesta min {min(all_field_mins):.2f} < thresh {self.thresh}")
            elif conf_overall < self.thresh:
                valid = False
                reasons_invalid.append(f"conf_overall {conf_overall:.2f} < thresh {self.thresh}")

            # guardar motivo
            self._last_valid_reasons = reasons_invalid
            return ShowposReading(x=x, y=y, z=z, pitch=pitch, yaw=yaw, vel=vel, confidence=float(conf_overall), valid=bool(valid), t_monotonic=t, raw_text=raw)
        except Exception as e:
            return ShowposReading(confidence=0.0, valid=False, t_monotonic=t, raw_text=f"exc {e}")


class ShowposTracker:
    """Filtra saltos imposibles según dt (max 300 u/s + margen) salvo respawn."""

    def __init__(self, jump_thresh: float = JUMP_THRESH, max_speed: float = 300.0, jump_margin: float = 100.0):
        self.jump_thresh = float(jump_thresh)
        self.max_speed = float(max_speed)
        self.jump_margin = float(jump_margin)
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
                # salto máximo según dt: 300 u/s + margen; si dt no disponible usar jump_thresh
                try:
                    dt = float(reading.t_monotonic - self.last.t_monotonic) if self.last is not None and self.last.t_monotonic is not None else 1.0
                    if dt <= 0:
                        dt = 0.1
                    max_jump = self.max_speed * dt + self.jump_margin
                    limit = max(max_jump, self.jump_thresh) if self.jump_thresh else max_jump
                except Exception:
                    limit = self.jump_thresh
                if dist > limit:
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
            motivo = "OK" if reading.valid else (reading.raw_text[:120] if reading.raw_text else "sin lectura")
            pitch_reason = getattr(reader, "_last_pitch_reason", "")
            field_debug = getattr(reader, "_last_field_debug", {})
            valid_reasons = getattr(reader, "_last_valid_reasons", [])
            if not reading.valid:
                if not reader.templates:
                    motivo = "sin plantillas"
                elif "sin lectura" in reading.raw_text:
                    motivo = reading.raw_text
                elif valid_reasons:
                    motivo = "; ".join(valid_reasons)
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
            # A5: por campo imprimir texto crudo, valor, score mínimo, motivo rechazo
            if field_debug:
                print("  Detalle por campo (texto crudo | valor | score mínimo | motivo):")
                for fld in ["x", "y", "z", "pitch", "yaw", "vel"]:
                    info = field_debug.get(fld)
                    if info:
                        print(f"    {fld}: raw='{info.get('raw')}' val={info.get('val')} min_score={info.get('min_score'):.3f} motivo={info.get('reason')}")
                if valid_reasons:
                    print(f"  Motivos invalid: {valid_reasons}")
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
