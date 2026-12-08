"""Utilidades de entrenamiento YOLO."""
from __future__ import annotations

from pathlib import Path
import yaml

from cs2bot.vision.classes import CLASS_NAMES


def build_train_args(
    data_yaml: str | Path,
    model: str = "yolov8n.pt",
    epochs: int = 50,
    imgsz: int = 640,
    batch: int = 16,
    device: str = "auto",
    project: str = "runs/detect",
    name: str = "cs2bot",
    patience: int = 20,
    seed: int = 0,
    workers: int = 8,
) -> dict:
    """Construye diccionario de argumentos para YOLO.train.

    Solo usa argumentos documentados: data, epochs, imgsz, batch, device, project, name, patience, seed, workers.
    """
    # device auto se resuelve después, pero lo dejamos como string para preflight
    # Si device es "auto", lo dejamos tal cual; el CLI lo resolverá a "0" o "cpu"
    return {
        "data": str(data_yaml),
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": batch,
        "device": device,
        "project": project,
        "name": name,
        "patience": patience,
        "seed": seed,
        "workers": workers,
    }


def preflight_dataset(data_yaml: str | Path) -> list[str]:
    """Verifica dataset YOLO. Devuelve lista de errores/avisos (errores y warnings mezclados).

    Errores: faltan claves, carpetas, imágenes sin label, names distinto.
    Avisos: <100 en train, val <20.
    El caller puede distinguir por prefijo, pero devolvemos todo como strings.
    """
    msgs: list[str] = []
    p = Path(data_yaml)
    if not p.exists():
        msgs.append(f"error: no existe {p}")
        return msgs
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
    except Exception as exc:
        msgs.append(f"error: no se pudo leer yaml {p}: {exc}")
        return msgs

    # Verificar claves
    for key in ("path", "train", "val", "names"):
        if key not in data:
            msgs.append(f"error: falta clave '{key}' en {p}")

    # Si faltan claves críticas, no seguir
    if any(k not in data for k in ("train", "val", "names")):
        return msgs

    # Resolver path base: si path es absoluto, usarlo, si no, relativo al yaml
    base_path = Path(data["path"]) if "path" in data and data["path"] else p.parent
    if not base_path.is_absolute():
        base_path = (p.parent / base_path).resolve()
    else:
        base_path = Path(base_path)

    # train/val pueden ser relativos a path
    train_rel = data["train"]
    val_rel = data["val"]
    train_path = (base_path / train_rel) if not Path(train_rel).is_absolute() else Path(train_rel)
    val_path = (base_path / val_rel) if not Path(val_rel).is_absolute() else Path(val_rel)

    # Verificar carpetas existen y tienen imágenes
    for label, dpath in [("train", train_path), ("val", val_path)]:
        if not dpath.exists():
            msgs.append(f"error: no existe carpeta {label} {dpath}")
            continue
        # buscar imágenes
        imgs = [f for f in dpath.glob("*") if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        if not imgs:
            msgs.append(f"error: carpeta {label} {dpath} no tiene imágenes")
            continue
        # cada imagen debe tener .txt en labels
        # labels path es base_path / "labels" / split ??? pero spec dice data.yaml train=images/train val=images/val
        # Entonces labels/train está en base_path/labels/train
        # Deducir labels path: si train es images/train, entonces labels es images reemplazado por labels
        # Intentar resolver: si train_rel es images/train, entonces labels/train es labels/train
        # General: reemplazar primer componente images por labels
        # Hacemos heurística: buscar labels correspondientes
        # Si train_path es .../images/train, entonces labels_path es .../labels/train
        # Construir a partir de base_path
        # Si train_rel contiene "images", reemplazar
        if "images" in train_rel:
            labels_rel = train_rel.replace("images", "labels")
            labels_path = (base_path / labels_rel) if not Path(labels_rel).is_absolute() else Path(labels_rel)
        elif "images" in train_path.as_posix():
            # fallback: reemplazar en path string compatible con Windows (\\) usando as_posix
            labels_path = Path(train_path.as_posix().replace("images", "labels"))
        else:
            labels_path = base_path / "labels" / label

        # Para val, similar
        if label == "val":
            if "images" in val_rel:
                val_labels_rel = val_rel.replace("images", "labels")
                val_labels_path = (base_path / val_labels_rel) if not Path(val_labels_rel).is_absolute() else Path(val_labels_rel)
            elif "images" in val_path.as_posix():
                val_labels_path = Path(val_path.as_posix().replace("images", "labels"))
            else:
                val_labels_path = labels_path  # ya calculado para train no sirve, recalcular
                # pero para val usamos su propio
                labels_path = val_labels_path
            # usar val_labels_path para chequeo val
            check_labels_path = val_labels_path
        else:
            check_labels_path = labels_path

        if not check_labels_path.exists():
            msgs.append(f"error: no existe labels {check_labels_path} para {label}")
        else:
            for img in imgs:
                label_file = check_labels_path / (img.stem + ".txt")
                if not label_file.exists():
                    msgs.append(f"error: imagen {img} no tiene label {label_file}")

        # warnings de cantidad
        if label == "train" and len(imgs) < 100:
            msgs.append(f"aviso: train tiene menos de 100 imágenes ({len(imgs)})")
        if label == "val" and len(imgs) < 20:
            msgs.append(f"aviso: val tiene menos de 20 imágenes ({len(imgs)})")

    # Verificar names coincide con CLASS_NAMES o single "player"
    names = data.get("names")
    if names is not None:
        # names puede ser dict {0: "ct", 1:"t"} o {0:"player"} o lista ["ct","t"]
        valid_two = list(CLASS_NAMES)  # ["ct","t"]
        valid_single = ["player"]
        actual: list[str] = []
        if isinstance(names, dict):
            try:
                actual = [names[i] for i in sorted(int(k) for k in names.keys())]
                if len(actual) != len(valid_two) and len(actual) != len(valid_single):
                    actual = [names[k] for k in sorted(names.keys())]
            except Exception:
                actual = list(names.values())
        elif isinstance(names, (list, tuple)):
            actual = list(names)
        else:
            actual = []
        if actual not in (valid_two, valid_single):
            msgs.append(f"error: names {actual} no coincide con {valid_two} ni {valid_single}")

    return msgs

