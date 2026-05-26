"""
BOA — Detección de dientes con YOLOv8 (Ultralytics).

Coloca tu modelo entrenado en models/modelo_dientes.pt (Roboflow / entrenamiento propio).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from patient_profile import PatientProfile, PROFILE_ADULTO
from perception import BocaTracker, InnerLipPolygon, MouthGeometry, MouthROI, QuadrantHandBlocks

# Rutas donde buscar pesos (en orden)
DEFAULT_MODEL_PATHS: tuple[str, ...] = (
    "models/modelo_dientes.pt",
    "models/best.pt",
    "modelo_dientes.pt",
)

BOX_COLOR = (255, 0, 255)
BOX_THICKNESS = 2
MIN_CONF_DEFAULT = 0.35


@dataclass(frozen=True)
class ToothDetection:
    """Una detección YOLO en coordenadas de frame."""

    class_id: int
    class_name: str
    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int
    cx: float
    cy: float
    fdi: Optional[int] = None


def _parse_fdi_from_label(label: str) -> Optional[int]:
    """Extrae número FDI de etiquetas como '21', 'tooth_31', 'FDI-18'."""
    digits = re.findall(r"\d{2}", label)
    if not digits:
        return None
    for token in digits:
        n = int(token)
        if 11 <= n <= 48 or 51 <= n <= 85:
            return n
    return None


def _quadrant_for_point(
    px: float,
    py: float,
    split: object,
) -> str:
    return BocaTracker.classify_quadrant(px, py, split)


def _fdi_for_quadrant(quadrant: str, profile: PatientProfile) -> tuple[int, ...]:
    return {
        "sup_izq": profile.quad_sup_izq,
        "sup_der": profile.quad_sup_der,
        "inf_izq": profile.quad_inf_izq,
        "inf_der": profile.quad_inf_der,
    }[quadrant]


def _quadrant_blocked(quadrant: str, hq: QuadrantHandBlocks) -> bool:
    return {
        "sup_izq": hq.sup_izq,
        "sup_der": hq.sup_der,
        "inf_izq": hq.inf_izq,
        "inf_der": hq.inf_der,
    }[quadrant]


class YOLOToothDetector:
    """Inferencia YOLOv8 en webcam y mapeo al odontograma FDI."""

    def __init__(
        self,
        model_path: str | Path,
        conf: float = MIN_CONF_DEFAULT,
        iou: float = 0.45,
        imgsz: int = 640,
    ) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "Instala ultralytics: pip install ultralytics"
            ) from exc

        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"No existe el modelo: {path}")

        self._model_path = path
        self._conf = conf
        self._iou = iou
        self._imgsz = imgsz
        self._model = YOLO(str(path))
        self._names: dict[int, str] = {
            int(k): str(v) for k, v in self._model.names.items()
        }

    @property
    def model_path(self) -> Path:
        return self._model_path

    @property
    def class_names(self) -> dict[int, str]:
        return dict(self._names)

    @classmethod
    def try_load(
        cls,
        paths: Sequence[str] = DEFAULT_MODEL_PATHS,
        conf: float = MIN_CONF_DEFAULT,
    ) -> Optional["YOLOToothDetector"]:
        for raw in paths:
            p = Path(raw)
            if p.is_file():
                try:
                    return cls(p, conf=conf)
                except Exception:
                    continue
        return None

    def predict(self, frame_bgr: np.ndarray) -> List[ToothDetection]:
        results = self._model.predict(
            frame_bgr,
            conf=self._conf,
            iou=self._iou,
            imgsz=self._imgsz,
            verbose=False,
        )
        out: List[ToothDetection] = []
        if not results:
            return out

        r = results[0]
        if r.boxes is None or len(r.boxes) == 0:
            return out

        for box in r.boxes:
            xyxy = box.xyxy[0].cpu().numpy()
            x1, y1, x2, y2 = (int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3]))
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            name = self._names.get(cls_id, f"class_{cls_id}")
            cx = (x1 + x2) * 0.5
            cy = (y1 + y2) * 0.5
            fdi = _parse_fdi_from_label(name)
            out.append(
                ToothDetection(
                    class_id=cls_id,
                    class_name=name,
                    confidence=conf,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    cx=cx,
                    cy=cy,
                    fdi=fdi,
                )
            )
        return out

    @staticmethod
    def filter_inside_mouth(
        detections: List[ToothDetection],
        inner_lip: Optional[InnerLipPolygon],
        roi_pad: int = 12,
        roi: Optional[MouthROI] = None,
    ) -> List[ToothDetection]:
        if inner_lip is not None:
            kept: List[ToothDetection] = []
            for d in detections:
                if (
                    cv2.pointPolygonTest(
                        inner_lip.points, (d.cx, d.cy), False
                    )
                    >= 0
                ):
                    kept.append(d)
            return kept

        if roi is None:
            return detections

        rx, ry = int(roi.x) - roi_pad, int(roi.y) - roi_pad
        rx2 = int(roi.x + roi.width) + roi_pad
        ry2 = int(roi.y + roi.height) + roi_pad
        return [
            d
            for d in detections
            if rx <= d.cx <= rx2 and ry <= d.cy <= ry2
        ]

    def build_fdi_active(
        self,
        detections: List[ToothDetection],
        profile: PatientProfile,
        geometry: MouthGeometry,
        inner_lip: Optional[InnerLipPolygon],
        roi: MouthROI,
        hand_quadrants: QuadrantHandBlocks,
    ) -> tuple[int, ...]:
        valid = set(profile.upper_fdi) | set(profile.lower_fdi)
        fdi_set: set[int] = set()

        for d in detections:
            if d.fdi is not None and d.fdi in valid:
                fdi_set.add(d.fdi)

        if fdi_set:
            return tuple(sorted(fdi_set))

        split = BocaTracker.mouth_quadrant_split(inner_lip, geometry, roi)
        quads_hit: set[str] = set()
        for d in detections:
            q = _quadrant_for_point(d.cx, d.cy, split)
            if not _quadrant_blocked(q, hand_quadrants):
                quads_hit.add(q)

        for q in quads_hit:
            for tooth in _fdi_for_quadrant(q, profile):
                if tooth in valid:
                    fdi_set.add(tooth)

        return tuple(sorted(fdi_set))

    def draw_detections(
        self,
        frame: np.ndarray,
        detections: List[ToothDetection],
    ) -> None:
        for d in detections:
            cv2.rectangle(
                frame, (d.x1, d.y1), (d.x2, d.y2), BOX_COLOR, BOX_THICKNESS, cv2.LINE_AA,
            )
            label = d.class_name
            if d.fdi is not None:
                label = f"FDI {d.fdi}"
            text = f"{label} {d.confidence:.2f}"
            cv2.putText(
                frame,
                text,
                (d.x1, max(14, d.y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                BOX_COLOR,
                1,
                cv2.LINE_AA,
            )
