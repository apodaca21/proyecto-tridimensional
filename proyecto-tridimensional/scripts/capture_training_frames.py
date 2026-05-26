#!/usr/bin/env python3
"""
Captura frames para entrenamiento YOLO (tecla S).

Guarda PNG + metadata JSON en data/captures/<sesion>/.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
CAPTURE_ROOT = ROOT / "data" / "captures"


def main() -> int:
    CAPTURE_ROOT.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = CAPTURE_ROOT / stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "metadata.jsonl"

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("No se pudo abrir la webcam.", file=sys.stderr)
        return 1

    count = 0
    print(f"Guardando en {out_dir}")
    print("S = captura   Q = salir")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            cv2.putText(
                frame,
                f"Capturas: {count}  [S] guardar  [Q] salir",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )
            cv2.imshow("BOA capture", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("s"), ord("S")):
                count += 1
                name = f"frame_{count:04d}.png"
                path = out_dir / name
                cv2.imwrite(str(path), frame)
                record = {
                    "file": name,
                    "t_unix": time.time(),
                    "note": "etiquetar en Roboflow o CVAT con clases inc_sup, inc_inf, ...",
                }
                with meta_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record) + "\n")
                print(f"  + {name}")
    finally:
        cap.release()
        cv2.destroyAllWindows()

    print(f"Listo: {count} imagenes en {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
