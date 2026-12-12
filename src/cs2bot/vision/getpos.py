"""Lector de posición vía console.log + getpos."""

from __future__ import annotations

import ctypes
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

# Regex estricto, permite prefijo fecha opcional:
# ^(?:\d{1,2}/\d{1,2}\s+\d{1,2}:\d{2}:\d{2}\s+)?setpos\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+);setang\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s*$
GETPOS_RE = re.compile(
    r"^(?:\d{1,2}/\d{1,2}\s+\d{1,2}:\d{2}:\d{2}\s+)?setpos\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+);setang\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s*$"
)

DEFAULT_STEAM_PATH = Path(r"C:\Program Files (x86)\Steam")
DEFAULT_LOG_REL = Path("steamapps/common/Counter-Strike Global Offensive/game/csgo/console.log")


@dataclass
class GetposReading:
    x: float | None = None
    y: float | None = None
    z: float | None = None
    pitch: float | None = None
    yaw: float | None = None
    roll: float | None = None
    line_raw: str = ""
    t_first_seen: float = 0.0
    valid: bool = False
    t_monotonic: float = 0.0  # alias for compatibility


def parse_getpos_line(line: str) -> GetposReading | None:
    """Parsea una línea, retorna GetposReading o None si no matchea."""
    line = line.strip()
    if not line:
        return None
    m = GETPOS_RE.match(line)
    if not m:
        return None
    try:
        vals = [float(m.group(i)) for i in range(1, 7)]
        # rechazar nan/inf
        for v in vals:
            if not (v == v and abs(v) != float("inf")):  # nan check
                return None
        x, y, z, pitch, yaw, roll = vals
        return GetposReading(x=x, y=y, z=z, pitch=pitch, yaw=yaw, roll=roll, line_raw=line, valid=True)
    except Exception:
        return None


def resolve_getpos_log_path(config_log_path: str | None = None) -> Path:
    """Autodetección del log, solo en Windows. Si log_path no vacío, usarlo."""
    if config_log_path:
        p = Path(config_log_path)
        if not p.exists():
            raise FileNotFoundError(f"getpos log_path configurado no existe: {p}")
        return p
    # Try Windows registry
    import sys
    if sys.platform == "win32":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam") as key:
                steam_path, _ = winreg.QueryValueEx(key, "SteamPath")
                if steam_path:
                    cand = Path(steam_path) / DEFAULT_LOG_REL
                    if cand.exists():
                        return cand
        except Exception:
            pass
        # Fallback default Steam path
        cand2 = DEFAULT_STEAM_PATH / DEFAULT_LOG_REL
        if cand2.exists():
            return cand2
        raise FileNotFoundError(f"No se encontró console.log. Verificá -condebug y SteamPath en HKCU\\Software\\Valve\\Steam\\SteamPath. Probado: {cand2}")
    else:
        # En Linux, no autodetectar, requerir log_path
        raise FileNotFoundError("getpos en Linux requiere log_path configurado (autodetección solo Windows)")


def _read_file_shared_windows(path: Path, max_bytes: int = 8192) -> bytes | None:
    """Lee cola con sharing en Windows via ctypes. Retorna bytes o None si falla (legacy, para compat)."""
    try:
        import ctypes
        from ctypes import wintypes

        GENERIC_READ = 0x80000000
        FILE_SHARE_READ = 0x00000001
        FILE_SHARE_WRITE = 0x00000002
        FILE_SHARE_DELETE = 0x00000004
        OPEN_EXISTING = 3
        FILE_ATTRIBUTE_NORMAL = 0x80
        INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        CreateFileW = kernel32.CreateFileW
        CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
        CreateFileW.restype = wintypes.HANDLE

        GetFileSizeEx = kernel32.GetFileSizeEx
        GetFileSizeEx.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.LARGE_INTEGER)]
        GetFileSizeEx.restype = wintypes.BOOL

        SetFilePointerEx = kernel32.SetFilePointerEx
        SetFilePointerEx.argtypes = [wintypes.HANDLE, wintypes.LARGE_INTEGER, ctypes.POINTER(wintypes.LARGE_INTEGER), wintypes.DWORD]
        SetFilePointerEx.restype = wintypes.BOOL

        ReadFile = kernel32.ReadFile
        ReadFile.argtypes = [wintypes.HANDLE, wintypes.LPVOID, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), wintypes.LPVOID]
        ReadFile.restype = wintypes.BOOL

        CloseHandle = kernel32.CloseHandle
        CloseHandle.argtypes = [wintypes.HANDLE]
        CloseHandle.restype = wintypes.BOOL

        handle = CreateFileW(str(path), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, None, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, None)
        if handle == INVALID_HANDLE_VALUE or handle is None or handle == 0:
            return None
        try:
            size = wintypes.LARGE_INTEGER(0)
            if not GetFileSizeEx(handle, ctypes.byref(size)):
                return None
            file_size = size.value
            if file_size == 0:
                return b""
            to_read = min(max_bytes, file_size)
            offset = file_size - to_read
            li_offset = wintypes.LARGE_INTEGER(offset)
            if not SetFilePointerEx(handle, li_offset, None, 0):  # FILE_BEGIN=0
                return None
            buf = ctypes.create_string_buffer(to_read)
            read = wintypes.DWORD(0)
            if not ReadFile(handle, buf, to_read, ctypes.byref(read), None):
                return None
            return buf.raw[: read.value]
        finally:
            CloseHandle(handle)
    except Exception:
        return None


def _read_range_shared_windows(path: Path, offset: int, size: int) -> bytes | None:
    """Lee rango [offset, size) con sharing en Windows. Retorna None si falla."""
    try:
        import ctypes
        from ctypes import wintypes

        GENERIC_READ = 0x80000000
        FILE_SHARE_READ = 0x00000001
        FILE_SHARE_WRITE = 0x00000002
        FILE_SHARE_DELETE = 0x00000004
        OPEN_EXISTING = 3
        FILE_ATTRIBUTE_NORMAL = 0x80
        INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        CreateFileW = kernel32.CreateFileW
        CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
        CreateFileW.restype = wintypes.HANDLE
        SetFilePointerEx = kernel32.SetFilePointerEx
        SetFilePointerEx.argtypes = [wintypes.HANDLE, wintypes.LARGE_INTEGER, ctypes.POINTER(wintypes.LARGE_INTEGER), wintypes.DWORD]
        SetFilePointerEx.restype = wintypes.BOOL
        ReadFile = kernel32.ReadFile
        ReadFile.argtypes = [wintypes.HANDLE, wintypes.LPVOID, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), wintypes.LPVOID]
        ReadFile.restype = wintypes.BOOL
        CloseHandle = kernel32.CloseHandle
        CloseHandle.argtypes = [wintypes.HANDLE]
        CloseHandle.restype = wintypes.BOOL
        handle = CreateFileW(str(path), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, None, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, None)
        if handle == INVALID_HANDLE_VALUE or handle is None or handle == 0:
            return None
        try:
            to_read = size - offset
            if to_read <= 0:
                return b""
            li_off = wintypes.LARGE_INTEGER(offset)
            if not SetFilePointerEx(handle, li_off, None, 0):
                return None
            buf = ctypes.create_string_buffer(to_read)
            read = wintypes.DWORD(0)
            if not ReadFile(handle, buf, to_read, ctypes.byref(read), None):
                return None
            return buf.raw[: read.value]
        finally:
            CloseHandle(handle)
    except Exception:
        return None


class GetposReader:
    """Lee console.log por offset, dedup por offset no por contenido."""

    def __init__(self, log_path: Path | str | None = None, clock: Callable[[], float] | None = None):
        self.log_path = Path(log_path) if log_path else None
        self.clock = clock or time.monotonic
        # offset-based dedup: registrar tamaño actual al iniciar
        self.last_offset: int = 0
        self._last_line: str | None = None  # compat, no usado para dedup
        self._last_reading: GetposReading | None = None
        if self.log_path is not None:
            try:
                import os
                if self.log_path.exists():
                    self.last_offset = os.stat(self.log_path).st_size
                else:
                    self.last_offset = 0
            except Exception:
                self.last_offset = 0

    def read(self) -> GetposReading | None:
        """Lee SOLO [last_offset, tamaño actual). Devuelve None si no hay bytes nuevos o solo inválidas."""
        if self.log_path is None:
            return None
        if not self.log_path.exists():
            return None
        try:
            import os, sys
            try:
                cur_size = os.stat(self.log_path).st_size
            except Exception:
                return None
            # archivo se achicó (rotación)
            if cur_size < self.last_offset:
                self.last_offset = 0
            if cur_size == self.last_offset:
                return None
            # leer rango
            data: bytes | None = None
            if sys.platform == "win32":
                data = _read_range_shared_windows(self.log_path, self.last_offset, cur_size)
            if data is None:
                try:
                    with open(self.log_path, "rb") as f:
                        f.seek(self.last_offset)
                        data = f.read(cur_size - self.last_offset)
                except Exception:
                    return None
            if not data:
                # avanzar offset igualmente si era vacío? cur_size ya avanza
                self.last_offset = cur_size
                return None
            # decodificar y buscar última válida en el rango nuevo
            text = data.decode("utf-8", errors="replace")
            lines = text.splitlines()
            best: GetposReading | None = None
            best_raw: str | None = None
            for line in reversed(lines):
                pr = parse_getpos_line(line)
                if pr:
                    best = pr
                    best_raw = line.strip()
                    break
            # avanzar offset siempre, aunque no haya válida
            prev_offset = self.last_offset
            self.last_offset = cur_size
            if best is None:
                return None
            now = float(self.clock())
            best.t_first_seen = now
            best.t_monotonic = now
            # guardar para compat / offset tracking
            self._last_line = best_raw
            self._last_reading = best
            # exponer offset/delta auxiliares si caller quiere
            try:
                best._offset_start = prev_offset  # type: ignore
                best._offset_end = cur_size  # type: ignore
            except Exception:
                pass
            return best
        except Exception:
            return None


# Tracker de velocidad
@dataclass
class GetposState:
    x: float | None = None
    y: float | None = None
    z: float | None = None
    pitch: float | None = None
    yaw: float | None = None
    pos_valid: bool = False
    pos_source: str = "getpos"
    pos_age_s: float = 0.0
    vel_x: float = 0.0
    vel_y: float = 0.0
    vel_z: float = 0.0
    vel_speed: float = 0.0
    t_first_seen: float = 0.0


class GetposTracker:
    """Calcula velocidad y validez por edad."""

    def __init__(self, max_speed: float = 350.0, max_age_s: float = 2.0):
        self.max_speed = float(max_speed)
        self.max_age_s = float(max_age_s)
        self.last: GetposReading | None = None
        self.state = GetposState()
        self.total_readings = 0
        self.distinct_readings = 0
        self.discarded_old = 0
        self.max_age_seen = 0.0

    def update(self, reading: GetposReading | None, now: float) -> GetposState:
        if reading is None:
            # sin lectura nueva, envejecer
            if self.last is not None:
                age = now - self.last.t_first_seen
                self.state.pos_age_s = age
                self.max_age_seen = max(self.max_age_seen, age)
                if age > self.max_age_s:
                    self.state.pos_valid = False
                    self.discarded_old += 1
            return self.state
        # hay lectura
        self.total_readings += 1
        age = now - reading.t_first_seen
        self.max_age_seen = max(self.max_age_seen, age)
        if age > self.max_age_s:
            self.state.pos_valid = False
            self.state.pos_age_s = age
            self.discarded_old += 1
            return self.state
        # Cada lectura con offset distinto es nueva, aunque contenido idéntico (offset dedup)
        # is_new por t_first_seen diferente
        is_new = self.last is None or reading.t_first_seen != self.last.t_first_seen
        if is_new:
            self.distinct_readings += 1
            # velocidad incluso si posiciones iguales -> 0
            if self.last is not None and reading.t_first_seen != self.last.t_first_seen:
                dt = reading.t_first_seen - self.last.t_first_seen
                if dt > 0.05:
                    dx = (reading.x or 0) - (self.last.x or 0)
                    dy = (reading.y or 0) - (self.last.y or 0)
                    dz = (reading.z or 0) - (self.last.z or 0)
                    vx = dx / dt
                    vy = dy / dt
                    vz = dz / dt
                    speed = (vx**2 + vy**2 + vz**2) ** 0.5
                    if speed > self.max_speed:
                        factor = self.max_speed / speed if speed != 0 else 0
                        vx *= factor
                        vy *= factor
                        vz *= factor
                        speed = self.max_speed
                    self.state.vel_x = vx
                    self.state.vel_y = vy
                    self.state.vel_z = vz
                    self.state.vel_speed = speed
                else:
                    # dt pequeño: no recalcular, pero si es primera vel ya 0
                    pass
            # actualizar estado
            self.state.x = reading.x
            self.state.y = reading.y
            self.state.z = reading.z
            self.state.pitch = reading.pitch
            self.state.yaw = reading.yaw
            self.state.pos_valid = True
            self.state.pos_source = "getpos"
            self.state.pos_age_s = age
            self.state.t_first_seen = reading.t_first_seen
            self.last = reading
        else:
            # mismo t_first_seen (no debería pasar con offset)
            self.state.pos_age_s = age
            if age > self.max_age_s:
                self.state.pos_valid = False
                self.discarded_old += 1
        return self.state
