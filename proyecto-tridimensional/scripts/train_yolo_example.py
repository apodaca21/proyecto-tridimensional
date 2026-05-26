#!/usr/bin/env python3
"""
Ejemplo: entrenar YOLOv8 con dataset dental (Roboflow o YAML local) y copiar pesos a BOA.

Uso Roboflow:
  export ROBOFLOW_API_KEY=tu_clave
  python scripts/train_yolo_example.py

Uso local:
  python scripts/train_yolo_example.py --local data/boa_mouth_groups.yaml
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_OUT = ROOT / "models" / "modelo_dientes.pt"

WORKSPACE = "teeth-dataset-vpwwg"
PROJECT = "teeth-detection-qb0wn"
VERSION = 1


def train_from_yaml(data_yaml: Path, epochs: int, imgsz: int) -> Path:
    from ultralytics import YOLO

    if not data_yaml.is_file():
        print(f"No se encontró {data_yaml}")
        sys.exit(1)

    print(f"Dataset local: {data_yaml.resolve()}")
    model = YOLO("yolov8n.pt")
    model.train(
        data=str(data_yaml.resolve()),
        epochs=epochs,
        imgsz=imgsz,
        batch=8,
        project=str(ROOT / "runs"),
        name="boa_local",
    )

    best = ROOT / "runs" / "detect" / "boa_local" / "weights" / "best.pt"
    if not best.is_file():
        candidates = sorted((ROOT / "runs" / "detect").glob("boa_local*/weights/best.pt"))
        if not candidates:
            candidates = sorted((ROOT / "runs" / "detect").glob("train*/weights/best.pt"))
        if not candidates:
            print("No se generó best.pt")
            sys.exit(1)
        best = candidates[-1]
    return best


def train_from_roboflow(epochs: int, imgsz: int) -> Path:
    import os

    from roboflow import Roboflow
    from ultralytics import YOLO

    api_key = os.environ.get("ROBOFLOW_API_KEY", "").strip()
    if not api_key:
        print("Define ROBOFLOW_API_KEY con tu clave de Roboflow.")
        sys.exit(1)

    rf = Roboflow(api_key=api_key)
    dataset = (
        rf.workspace(WORKSPACE)
        .project(PROJECT)
        .version(VERSION)
        .download("yolov8", location=str(ROOT / "data" / "dental"))
    )
    data_yaml = Path(dataset.location) / "data.yaml"
    if not data_yaml.is_file():
        print(f"No se encontró data.yaml en {dataset.location}")
        sys.exit(1)

    print(f"Dataset Roboflow: {data_yaml}")
    model = YOLO("yolov8n.pt")
    model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=8,
        project=str(ROOT / "runs"),
        name="boa_roboflow",
    )

    best = ROOT / "runs" / "detect" / "boa_roboflow" / "weights" / "best.pt"
    if not best.is_file():
        candidates = sorted((ROOT / "runs" / "detect").glob("*/weights/best.pt"))
        if not candidates:
            print("No se generó best.pt")
            sys.exit(1)
        best = candidates[-1]
    return best


def main() -> int:
    parser = argparse.ArgumentParser(description="Entrenar YOLOv8 para BOA")
    parser.add_argument(
        "--local",
        type=str,
        default="",
        help="Ruta a data.yaml (ej. data/boa_mouth_groups.yaml)",
    )
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    try:
        if args.local:
            yaml_path = Path(args.local)
            if not yaml_path.is_absolute():
                yaml_path = ROOT / yaml_path
            best = train_from_yaml(yaml_path, args.epochs, args.imgsz)
        else:
            best = train_from_roboflow(args.epochs, args.imgsz)
    except ImportError:
        print("Instala: pip install roboflow ultralytics")
        return 1

    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, MODEL_OUT)
    print(f"Modelo listo: {MODEL_OUT}")
    print("Colab export ONNX: yolo export model=best.pt format=onnx imgsz=640")
    print("Ejecuta: python main.py y trackbar Deteccion = 1")
    return 0


if __name__ == "__main__":
    sys.exit(main())
