"""Regresión encoding UTF-8: tildes y escaneo estático de src/."""
import csv
import json
import ast
import pathlib
import re
from pathlib import Path


def test_roundtrip_tildes(tmp_path):
    """Escribir y leer episodes.csv, summary.json, report.md y resumen.txt con tildes."""
    # 1) episodes.csv con tildes en datos
    csv_path = tmp_path / "episodes.csv"
    cols = ["episode", "kills", "nota"]
    rows = [{"episode": 1, "kills": 2, "nota": "daño con ñ y áéíóú cañón"}]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    with open(csv_path, newline="", encoding="utf-8") as f:
        r = list(csv.DictReader(f))
        assert r[0]["nota"] == "daño con ñ y áéíóú cañón"

    # 2) summary.json con tildes
    summary_path = tmp_path / "summary.json"
    data = {"meta": {"name": "exp_cañón_áéí"}, "stats": {"kills": {"mean": 1, "n": 1}}}
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    with open(summary_path, encoding="utf-8") as f:
        loaded = json.load(f)
        assert loaded["meta"]["name"] == "exp_cañón_áéí"
    # también via Path.read_text/write_text
    summary_path2 = tmp_path / "summary2.json"
    summary_path2.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    assert json.loads(summary_path2.read_text(encoding="utf-8"))["meta"]["name"] == "exp_cañón_áéí"

    # 3) report.md con tildes
    report_path = tmp_path / "report.md"
    md = "# Reporte cañón\nMétrica: daño áéí óú ñ\n"
    report_path.write_text(md, encoding="utf-8")
    assert "cañón" in report_path.read_text(encoding="utf-8")

    # 4) resumen.txt con tildes
    resumen_path = tmp_path / "resumen.txt"
    txt = "Atascos: 1\nNota: cañón con tildes áéíóú ñ\n"
    resumen_path.write_text(txt, encoding="utf-8")
    assert "cañón" in resumen_path.read_text(encoding="utf-8")

    # 5) episodes.csv via Path open textual también debe sobrevivir tildes si se usa encoding correcto
    # Verificar que sin encoding fallaría en cp1252 simulado no es necesario aquí, solo que el roundtrip no pierda datos
    assert csv_path.read_text(encoding="utf-8").__contains__("cañón")


def test_static_no_missing_encoding_in_src():
    """Escaneo estático: ningún archivo en src/ debe tener open/read_text/write_text sin encoding."""
    src_root = Path("src")
    # También revisar tests/ si se quiere, pero el requisito es src/
    # Usaremos AST para detectar llamadas sin encoding
    missing = []

    for py in src_root.rglob("*.py"):
        try:
            source = py.read_text(encoding="utf-8")
        except Exception as e:
            missing.append(f"{py}: no se pudo leer: {e}")
            continue
        try:
            tree = ast.parse(source, filename=str(py))
        except SyntaxError as e:
            missing.append(f"{py}: syntax error {e}")
            continue

        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                # detectar open(...)
                func = node.func
                is_open = False
                is_read_text = False
                is_write_text = False
                if isinstance(func, ast.Name) and func.id == "open":
                    is_open = True
                elif isinstance(func, ast.Attribute):
                    if func.attr == "open":
                        # Path.open or file.open
                        is_open = True
                    elif func.attr == "read_text":
                        is_read_text = True
                    elif func.attr == "write_text":
                        is_write_text = True
                if is_open or is_read_text or is_write_text:
                    # Verificar si tiene keyword encoding
                    has_encoding = any(kw.arg == "encoding" for kw in node.keywords)
                    # Para open, permitir modo binario "rb"/"wb" sin encoding (no es texto)
                    if is_open and not has_encoding:
                        # si modo contiene 'b', es binario, permitir
                        mode = None
                        # args[1] puede ser modo si existe
                        if len(node.args) >= 2:
                            # segundo arg es mode si es constante string
                            a1 = node.args[1]
                            if isinstance(a1, ast.Constant) and isinstance(a1.value, str):
                                mode = a1.value
                        # también keywords mode
                        for kw in node.keywords:
                            if kw.arg == "mode" and isinstance(kw.value, ast.Constant):
                                mode = kw.value.value
                        if mode and "b" in mode:
                            continue
                        # Si es open sin encoding y no binario, es error
                        missing.append(f"{py}:{node.lineno} open sin encoding")
                    elif (is_read_text or is_write_text) and not has_encoding:
                        missing.append(f"{py}:{node.lineno} {func.attr} sin encoding")

    # Mensaje útil: listar archivos con problema
    assert not missing, f"Archivos en src/ con open/read_text/write_text sin encoding=\"utf-8\":\n" + "\n".join(missing)

    # Chequeo adicional simple con regex para capturar casos que AST no ve (ej. open dentro de yaml.safe_load)
    # Ya cubierto por AST porque open sigue siendo Call, pero por si acaso hacemos grep
    pattern_open = re.compile(r'\bopen\s*\(')
    for py in src_root.rglob("*.py"):
        text = py.read_text(encoding="utf-8")
        for i, line in enumerate(text.splitlines(), start=1):
            if pattern_open.search(line) and "encoding" not in line:
                # si línea es binaria o comentario, ignorar; ya reportado en AST, no duplicar
                # Solo reportar si AST no lo detectó por modo binario falso positivo, pero evitar ruido
                pass
