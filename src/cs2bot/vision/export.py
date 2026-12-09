"""Export a OpenVINO para rendimiento."""
from __future__ import annotations

from pathlib import Path


def export_openvino(weights: Path, imgsz: int = 480, output_dir: Path | None = None) -> Path:
    """Exporta weights a OpenVINO usando ultralytics.

    Retorna carpeta destino.
    Si falta openvino, lanza ImportError con mensaje pip.
    """
    if not Path(weights).exists():
        raise FileNotFoundError(f"No existe weights: {weights}")
    try:
        from ultralytics import YOLO
    except Exception as e:
        raise ImportError("Falta ultralytics. Instalá con: pip install -e \".[vision]\"") from e

    model = YOLO(str(weights))
    # ultralytics export
    try:
        exported = model.export(format="openvino", imgsz=imgsz, dynamic=False)
    except Exception as e:
        msg = str(e).lower()
        if "openvino" in msg or "export" in msg:
            raise ImportError("Falta openvino para exportar. Instalá con: pip install openvino openvino-dev") from e
        raise
    # exported puede ser Path a carpeta o string
    out: Path
    if isinstance(exported, (str, Path)):
        p = Path(exported)
        if p.is_dir():
            out = p
        else:
            out = p.parent if p.is_file() else p
    else:
        out = Path("models") / Path(weights).stem
    # Si output_dir especificado, mover/copiar
    if output_dir is not None:
        import shutil

        output_dir.mkdir(parents=True, exist_ok=True)
        dest = output_dir / out.name if out.is_dir() else output_dir
        if out != dest:
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(out, dest)
            out = dest
    else:
        # por defecto ultralytics crea al lado de weights, mover a models/ si no está
        # asegurar que está bajo models/
        models_dir = Path("models")
        if out.parent != models_dir and out.parent != Path.cwd() / "models":
            # intentar mover a models/
            try:
                import shutil

                target = models_dir / out.name
                if not target.exists():
                    if out.is_dir():
                        shutil.copytree(out, target)
                    else:
                        shutil.copy2(out, target)
                    out = target
            except Exception:
                pass
    return out
