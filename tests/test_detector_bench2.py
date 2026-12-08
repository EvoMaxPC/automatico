"""Tests para 6B-BENCH2: save-dir, resumen, warmup y captura vacía."""
import time
from pathlib import Path

import cv2
import numpy as np
from typer.testing import CliRunner

from cs2bot.main import app

runner = CliRunner()


def _patch_common(monkeypatch, tmp_path):
    """Parches comunes: safety, vision_extra, config, capture, emergency."""
    monkeypatch.setattr("cs2bot.main.assert_safe_environment", lambda cfg: None)
    monkeypatch.setattr("cs2bot.main._require_vision_extra", lambda: None)
    monkeypatch.setattr("cs2bot.safety.is_cs2_running", lambda *a, **k: False)
    from cs2bot.config import load_config

    cfg = load_config()
    monkeypatch.setattr("cs2bot.main.load_config", lambda *a, **k: cfg)
    monkeypatch.setattr("cs2bot.config.load_config", lambda *a, **k: cfg)

    class FakeEmergency:
        def __init__(self, *a, **k):
            self.triggered = False

        def start(self):
            pass

        def stop(self):
            pass

        def wait(self, timeout=None):
            return False

    monkeypatch.setattr("cs2bot.control.emergency.EmergencyStop", FakeEmergency)
    return cfg


def _make_fake_clock(increment=0.1):
    counter = [0.0]

    def fake():
        counter[0] += increment
        return counter[0]

    return fake


def test_save_dir_saves_det_and_empty_with_caps(tmp_path, monkeypatch):
    """Verifica guardado con throttling 0.5s, tope 60 y hasta 10 vacíos repartidos."""
    cfg = _patch_common(monkeypatch, tmp_path)

    # Captura: alterna frames con std alto para no disparar aviso excepto si queremos
    class FakeCapture:
        def __init__(self, cfg):
            self.n = 0

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def close(self):
            pass

        def grab(self):
            self.n += 1
            # frame con variación para que std no sea 0
            # usar patrón determinístico con ruido
            arr = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
            return arr

    monkeypatch.setattr("cs2bot.capture.screen.ScreenCapture", FakeCapture)

    from cs2bot.vision.detector import Detection

    # Backend que alterna 0,1,2 dets cíclicamente
    class FakeBackend:
        def __init__(self, *a, **k):
            self.calls = 0

        def predict(self, frame):
            self.calls += 1
            mod = self.calls % 4
            if mod == 0:
                return []
            elif mod == 1:
                return [Detection(cls=0, name="ct", conf=0.9, x1=10, y1=10, x2=50, y2=50)]
            elif mod == 2:
                return [
                    Detection(cls=0, name="ct", conf=0.8, x1=0, y1=0, x2=10, y2=10),
                    Detection(cls=1, name="t", conf=0.75, x1=20, y1=20, x2=30, y2=30),
                ]
            else:
                return [
                    Detection(cls=0, name="ct", conf=0.6, x1=0, y1=0, x2=10, y2=10),
                    Detection(cls=0, name="ct", conf=0.7, x1=10, y1=10, x2=20, y2=20),
                    Detection(cls=1, name="t", conf=0.85, x1=30, y1=30, x2=40, y2=40),
                ]

    monkeypatch.setattr("cs2bot.vision.detector.UltralyticsBackend", FakeBackend)

    # Mock tiempo para determinismo: increment 0.07 => ~0.56 por frame, throttling 0.5 se activa cada frame
    fake_clock = _make_fake_clock(increment=0.07)
    monkeypatch.setattr(time, "perf_counter", fake_clock)

    weights = tmp_path / "best.pt"
    weights.write_bytes(b"dummy")
    save_dir = tmp_path / "bench_out"

    result = runner.invoke(
        app,
        ["detector-bench", "--weights", str(weights), "--seconds", "2", "--save-dir", str(save_dir)],
    )
    assert result.exit_code == 0, f"{result.output}\n{result.exception}"
    # verificar que se creó save_dir
    assert save_dir.exists()
    jpgs = list(save_dir.glob("*.jpg"))
    # debe haber al menos algunos guardados, pero respetando topes
    assert len(jpgs) > 0, "no se guardó ningún jpg"
    assert len(jpgs) <= 70, f"tope 60+10 excedido: {len(jpgs)}"
    # verificar naming pattern
    for p in jpgs:
        name = p.name
        assert name.startswith("t"), name
        assert "det_c" in name, name
        assert name.endswith(".jpg")
        # check que incluye segundo con 3 dígitos
        assert len(name.split("s_")[0]) == 4, name  # tXXX
    # verificar que no más de 10 vacíos
    empties = [p for p in jpgs if "_0det_" in p.name]
    assert len(empties) <= 10, f"empties {len(empties)} >10"
    # verificar que con detecciones no más de 60 (en este caso 2s => max 4 con 0.5)
    with_det = [p for p in jpgs if "_0det_" not in p.name]
    assert len(with_det) <= 60
    # throttling: en 2s con 0.5 => max 4 guardados con det si tiempo 0.07*8=0.56 por frame => max 4
    # verificar que no se guardaron más de 5 con det (tolerante)
    assert len(with_det) <= 5, f"throttling falló: {len(with_det)} >5 en 2s"
    # verificar resumen.txt existe y contiene métricas
    resumen = save_dir / "resumen.txt"
    assert resumen.exists(), "resumen.txt no creado"
    txt = resumen.read_text(encoding="utf-8")
    assert "Frames con 0 detecciones" in txt
    assert "Frames con 1 deteccion" in txt
    assert "Frames con 2 detecciones" in txt
    assert "Frames con 3+ detecciones" in txt
    assert "Confianza media" in txt
    # también impreso en consola
    assert "Resumen detecciones" in result.output
    assert "Confianza media" in result.output


def test_summary_counts_and_confidence(tmp_path, monkeypatch):
    """Resumen numérico correcto con backend determinístico."""
    cfg = _patch_common(monkeypatch, tmp_path)

    class FakeCapture:
        def __init__(self, cfg):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def close(self):
            pass

        def grab(self):
            # frame con variación para evitar aviso
            return np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8)

    monkeypatch.setattr("cs2bot.capture.screen.ScreenCapture", FakeCapture)

    from cs2bot.vision.detector import Detection

    # Patrón fijo: 0,1,1,2,3,0,1... pero controlamos counts
    seq = [
        [],  # 0
        [Detection(cls=0, name="ct", conf=0.9, x1=0, y1=0, x2=10, y2=10)],  # 1
        [Detection(cls=0, name="ct", conf=0.8, x1=0, y1=0, x2=10, y2=10)],  # 1
        [Detection(cls=0, name="ct", conf=0.5, x1=0, y1=0, x2=10, y2=10), Detection(cls=1, name="t", conf=0.6, x1=0, y1=0, x2=10, y2=10)],  # 2
        [Detection(cls=0, name="ct", conf=0.7, x1=0, y1=0, x2=10, y2=10), Detection(cls=0, name="ct", conf=0.7, x1=0, y1=0, x2=10, y2=10), Detection(cls=0, name="ct", conf=0.7, x1=0, y1=0, x2=10, y2=10)],  # 3
    ]

    class FakeBackend:
        def __init__(self, *a, **k):
            self.i = 0

        def predict(self, frame):
            # ciclar sobre seq
            res = seq[self.i % len(seq)]
            self.i += 1
            return res

    monkeypatch.setattr("cs2bot.vision.detector.UltralyticsBackend", FakeBackend)
    # usar reloj con increment pequeño para que todos los frames caigan dentro de 1s y throttling limite pero no afecte resumen
    fake_clock = _make_fake_clock(increment=0.02)
    monkeypatch.setattr(time, "perf_counter", fake_clock)

    weights = tmp_path / "best.pt"
    weights.write_bytes(b"dummy")
    save_dir = tmp_path / "out2"
    result = runner.invoke(
        app,
        ["detector-bench", "--weights", str(weights), "--seconds", "1", "--save-dir", str(save_dir)],
    )
    assert result.exit_code == 0, result.output
    # Analizar resumen: contar frames y verificar consistencia
    # El número total de frames debe ser >0 y resumen debe sumar total
    txt = (save_dir / "resumen.txt").read_text(encoding="utf-8")
    # extraer números de líneas
    import re

    def extract(pattern, text):
        m = re.search(pattern, text)
        return int(m.group(1)) if m else None

    c0 = extract(r"Frames con 0 detecciones:\s+(\d+)", txt)
    c1 = extract(r"Frames con 1 deteccion:\s+(\d+)", txt)
    c2 = extract(r"Frames con 2 detecciones:\s+(\d+)", txt)
    c3 = extract(r"Frames con 3\+ detecciones:\s+(\d+)", txt)
    assert c0 is not None and c1 is not None and c2 is not None and c3 is not None
    total = c0 + c1 + c2 + c3
    # total debe coincidir con Frames: X en ...
    m = re.search(r"Frames:\s+(\d+)", txt)
    assert m
    assert total == int(m.group(1)), f"suma buckets {total} != total {m.group(1)}"
    # verificar confianza media: calcular esperado aproximado
    # seq confidences: 0.9,0.8,0.5+0.6,0.7*3 => total conf sum =0.9+0.8+1.1+2.1=4.9 por cada 5 frames cíclicos
    # si total frames N, promedio debería estar cerca de 4.9/ (dets per cycle 7/5=1.4) => 0.7
    # extraer confianza media
    m2 = re.search(r"Confianza media:\s+([0-9.]+)", txt)
    assert m2
    mean_conf = float(m2.group(1))
    assert 0.5 < mean_conf < 0.9, f"mean_conf {mean_conf} fuera de rango"
    # consola debe tener mismos números
    assert f"Frames con 0 detecciones: {c0}" in result.output


def test_uniform_warning(tmp_path, monkeypatch):
    """Si frame es uniforme (negro) debe avisar."""
    cfg = _patch_common(monkeypatch, tmp_path)

    class UniformCapture:
        def __init__(self, cfg):
            self.first = True

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def close(self):
            pass

        def grab(self):
            # primer frame negro uniforme std 0
            return np.zeros((32, 32, 3), dtype=np.uint8)

    monkeypatch.setattr("cs2bot.capture.screen.ScreenCapture", UniformCapture)

    from cs2bot.vision.detector import Detection

    class FakeBackend:
        def __init__(self, *a, **k):
            pass

        def predict(self, frame):
            return []

    monkeypatch.setattr("cs2bot.vision.detector.UltralyticsBackend", FakeBackend)
    fake_clock = _make_fake_clock(increment=0.05)
    monkeypatch.setattr(time, "perf_counter", fake_clock)

    weights = tmp_path / "best.pt"
    weights.write_bytes(b"dummy")
    result = runner.invoke(app, ["detector-bench", "--weights", str(weights), "--seconds", "0.3"])
    assert result.exit_code == 0
    assert "La captura parece vacía: ¿está CS2 al frente?" in result.output

    # Ahora con frame variado no debe avisar
    class VariedCapture:
        def __init__(self, cfg):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def close(self):
            pass

        def grab(self):
            return np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8)

    monkeypatch.setattr("cs2bot.capture.screen.ScreenCapture", VariedCapture)
    fake_clock2 = _make_fake_clock(increment=0.05)
    monkeypatch.setattr(time, "perf_counter", fake_clock2)
    result2 = runner.invoke(app, ["detector-bench", "--weights", str(weights), "--seconds", "0.3"])
    assert result2.exit_code == 0
    assert "La captura parece vacía" not in result2.output


def test_warmup_and_first_latency(tmp_path, monkeypatch):
    """Primeros 5s descartados y latencia primer frame reportada."""
    cfg = _patch_common(monkeypatch, tmp_path)

    class FakeCapture:
        def __init__(self, cfg):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def close(self):
            pass

        def grab(self):
            return np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8)

    monkeypatch.setattr("cs2bot.capture.screen.ScreenCapture", FakeCapture)

    from cs2bot.vision.detector import Detection

    class FakeBackend:
        def __init__(self, *a, **k):
            pass

        def predict(self, frame):
            return [Detection(cls=0, name="ct", conf=0.9, x1=0, y1=0, x2=10, y2=10)]

    monkeypatch.setattr("cs2bot.vision.detector.UltralyticsBackend", FakeBackend)

    # Para probar warmup necesitamos seconds >5
    fake_clock = _make_fake_clock(increment=0.05)
    monkeypatch.setattr(time, "perf_counter", fake_clock)

    weights = tmp_path / "best.pt"
    weights.write_bytes(b"dummy")
    save_dir = tmp_path / "warmup_out"
    result = runner.invoke(
        app,
        ["detector-bench", "--weights", str(weights), "--seconds", "6", "--save-dir", str(save_dir)],
    )
    assert result.exit_code == 0, result.output
    # debe reportar primer frame
    assert "Latencia primer frame" in result.output
    # debe indicar sin calentamiento ya que >5s
    assert "sin calentamiento" in result.output.lower()
    assert "5s" in result.output or "5 s" in result.output or "sin calentamiento 5s" in result.output.lower()

    # con corrida corta <5s debe usar fallback sin descarte
    fake_clock2 = _make_fake_clock(increment=0.05)
    monkeypatch.setattr(time, "perf_counter", fake_clock2)
    result2 = runner.invoke(app, ["detector-bench", "--weights", str(weights), "--seconds", "0.5"])
    assert result2.exit_code == 0
    assert "Latencia primer frame" in result2.output
    # en corta debe decir sin descarte o corrida <5s
    assert "sin descarte" in result2.output.lower() or "corrida <5s" in result2.output


def test_save_last_still_works_with_save_dir(tmp_path, monkeypatch):
    """--save-last debe seguir funcionando junto a --save-dir."""
    cfg = _patch_common(monkeypatch, tmp_path)

    class FakeCapture:
        def __init__(self, cfg):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def close(self):
            pass

        def grab(self):
            return np.zeros((32, 32, 3), dtype=np.uint8) + 100

    monkeypatch.setattr("cs2bot.capture.screen.ScreenCapture", FakeCapture)

    from cs2bot.vision.detector import Detection

    class FakeBackend:
        def __init__(self, *a, **k):
            pass

        def predict(self, frame):
            return [Detection(cls=0, name="ct", conf=0.95, x1=1, y1=1, x2=10, y2=10)]

    monkeypatch.setattr("cs2bot.vision.detector.UltralyticsBackend", FakeBackend)
    fake_clock = _make_fake_clock(increment=0.05)
    monkeypatch.setattr(time, "perf_counter", fake_clock)

    weights = tmp_path / "best.pt"
    weights.write_bytes(b"dummy")
    save_last = tmp_path / "last.jpg"
    save_dir = tmp_path / "both"
    result = runner.invoke(
        app,
        [
            "detector-bench",
            "--weights",
            str(weights),
            "--seconds",
            "0.5",
            "--save-last",
            str(save_last),
            "--save-dir",
            str(save_dir),
        ],
    )
    assert result.exit_code == 0, result.output
    assert save_last.exists(), "save-last no creado"
    assert (save_dir / "resumen.txt").exists()
    assert len(list(save_dir.glob("*.jpg"))) >= 1
    assert "Último frame guardado en" in result.output


def test_save_dir_caps_60_and_10(tmp_path, monkeypatch):
    """Fuerza muchas detecciones y verifica topes estrictos."""
    cfg = _patch_common(monkeypatch, tmp_path)

    class FakeCapture:
        def __init__(self, cfg):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def close(self):
            pass

        def grab(self):
            return np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8)

    monkeypatch.setattr("cs2bot.capture.screen.ScreenCapture", FakeCapture)

    from cs2bot.vision.detector import Detection

    class AlwaysDetBackend:
        def __init__(self, *a, **k):
            pass

        def predict(self, frame):
            return [Detection(cls=0, name="ct", conf=0.88, x1=0, y1=0, x2=10, y2=10)]

    monkeypatch.setattr("cs2bot.vision.detector.UltralyticsBackend", AlwaysDetBackend)
    # incremento pequeño para generar muchos frames en mock time
    fake_clock = _make_fake_clock(increment=0.01)
    monkeypatch.setattr(time, "perf_counter", fake_clock)

    weights = tmp_path / "best.pt"
    weights.write_bytes(b"dummy")
    save_dir = tmp_path / "cap60"
    # 6 segundos con 0.01*8=0.08 por frame => ~75 frames, throttling 0.5 => max 12 saves con det
    result = runner.invoke(app, ["detector-bench", "--weights", str(weights), "--seconds", "3", "--save-dir", str(save_dir)])
    assert result.exit_code == 0, result.output
    jpgs = list(save_dir.glob("*.jpg"))
    with_det = [p for p in jpgs if "_0det_" not in p.name]
    assert len(with_det) <= 60
    assert len(with_det) <= 7  # 3/0.5=6 +1

    # Ahora probar empty cap 10: backend siempre vacío
    class EmptyBackend:
        def __init__(self, *a, **k):
            pass

        def predict(self, frame):
            return []

    monkeypatch.setattr("cs2bot.vision.detector.UltralyticsBackend", EmptyBackend)
    fake_clock2 = _make_fake_clock(increment=0.01)
    monkeypatch.setattr(time, "perf_counter", fake_clock2)
    save_dir2 = tmp_path / "cap10"
    result2 = runner.invoke(app, ["detector-bench", "--weights", str(weights), "--seconds", "3", "--save-dir", str(save_dir2)])
    assert result2.exit_code == 0
    jpgs2 = list(save_dir2.glob("*.jpg"))
    assert len(jpgs2) <= 10, f"empty cap excedido {len(jpgs2)}"
