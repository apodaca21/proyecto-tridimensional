"""
BOA — Boca Optical Assistant | Capa 2: Percepción.

Face Mesh: ROI de boca, polígono de labio interior y geometría (MAR/yaw).
Hands: intersección geométrica mano ↔ boca (sin heurística de color).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np

from pose_estimator import PoseTracker

MOUTH_LANDMARKS: tuple[int, ...] = (0, 13, 14, 17, 61, 291)
FACE_FALLBACK_LANDMARKS: tuple[int, ...] = (1, 152, 10, 338)

INNER_LIP_LANDMARKS: tuple[int, ...] = (
    78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317,
    14, 87, 178, 88, 95,
)

LEFT_MOUTH_CORNER = 61
RIGHT_MOUTH_CORNER = 291
HAND_KNUCKLE_INDICES: tuple[int, ...] = (0, 5, 9, 13, 17)
FINGER_TIP_INDICES: tuple[int, ...] = (8, 12, 16, 20)
FINGER_CONTACT_INDICES: tuple[int, ...] = (4, 8, 12, 16, 20)
MIN_INNER_LIP_AREA = 80.0


@dataclass(frozen=True)
class MouthGeometry:
    corner_left_x: float
    corner_right_x: float
    upper_lip_y: float
    lower_lip_y: float
    nose_x: float
    nose_y: float
    chin_y: float
    cheek_left_x: float
    cheek_right_x: float


@dataclass(frozen=True)
class InnerLipPolygon:
    """Polígono 2D del labio interior (coordenadas de frame, int32)."""

    points: np.ndarray
    bbox: tuple[int, int, int, int]

    @property
    def x(self) -> int:
        return self.bbox[0]

    @property
    def y(self) -> int:
        return self.bbox[1]

    @property
    def width(self) -> int:
        return self.bbox[2]

    @property
    def height(self) -> int:
        return self.bbox[3]


@dataclass(frozen=True)
class MouthROI:
    center_x: float
    center_y: float
    width: int
    height: int
    x: int
    y: int


@dataclass(frozen=True)
class MouthQuadrantSplit:
    """Líneas de corte en coords de frame (vista espejo del paciente)."""

    mid_x: float
    arch_mid_y: float
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass(frozen=True)
class QuadrantHandBlocks:
    """Bloqueo por cuadrante (vista espejo: como lo ve el usuario en pantalla)."""

    sup_izq: bool = False
    sup_der: bool = False
    inf_izq: bool = False
    inf_der: bool = False

    @property
    def any_blocked(self) -> bool:
        return self.sup_izq or self.sup_der or self.inf_izq or self.inf_der

    @property
    def blocks_upper(self) -> bool:
        return self.sup_izq or self.sup_der

    @property
    def blocks_lower(self) -> bool:
        return self.inf_izq or self.inf_der


@dataclass(frozen=True)
class TrackingSnapshot:
    roi: MouthROI
    geometry: MouthGeometry
    inner_lip: Optional[InnerLipPolygon]
    from_mouth_landmarks: bool
    hand_blocking: bool = False
    hand_quadrants: QuadrantHandBlocks = field(default_factory=QuadrantHandBlocks)
    hand_blocks_upper: bool = False
    hand_blocks_lower: bool = False
    pose_image_points: Optional[np.ndarray] = None


class BocaTracker:
    """Rastrea boca (Face Mesh) y oclusión por mano (Hands, geométrico)."""

    def __init__(
        self,
        padding_ratio: float = 0.22,
        process_scale: float = 1.0,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.4,
    ) -> None:
        if not 0.0 <= padding_ratio <= 1.0:
            raise ValueError("padding_ratio debe estar en [0, 1].")
        if not 0.1 <= process_scale <= 1.0:
            raise ValueError("process_scale debe estar en (0.1, 1.0].")

        self._padding_ratio = padding_ratio
        self._process_scale = process_scale
        self._mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            model_complexity=0,
            min_detection_confidence=0.4,
            min_tracking_confidence=0.35,
        )

    def get_mouth_roi(self, frame_bgr: np.ndarray) -> Optional[MouthROI]:
        snap = self.analyze_frame(frame_bgr)
        return snap.roi if snap else None

    def analyze_frame(self, frame_bgr: np.ndarray) -> Optional[TrackingSnapshot]:
        self._validate_frame(frame_bgr)

        height, width = frame_bgr.shape[:2]
        inference_frame, scale_x, scale_y = self._prepare_inference_frame(
            frame_bgr, width, height
        )

        rgb = cv2.cvtColor(inference_frame, cv2.COLOR_BGR2RGB)
        results = self._mesh.process(rgb)

        if not results.multi_face_landmarks:
            return None

        landmarks = results.multi_face_landmarks[0].landmark
        inf_h, inf_w = inference_frame.shape[:2]

        mouth_roi = self._roi_from_landmarks(
            landmarks, MOUTH_LANDMARKS, inf_w, inf_h, scale_x, scale_y, width, height
        )
        geom = self._geometry_from_landmarks(
            landmarks, inf_w, inf_h, scale_x, scale_y
        )
        if mouth_roi is not None:
            hand_results = self._run_hands_on_crop(frame_bgr, mouth_roi)
            inner_lip = self._inner_lip_polygon(
                landmarks, inf_w, inf_h, scale_x, scale_y, width, height
            )
            hand_blocking, hand_q = self._detect_hand_blocking(
                mouth_roi, inner_lip, geom, hand_results
            )
            pose_pts = PoseTracker.extract_image_points(
                landmarks, width, height, inf_w, inf_h, scale_x, scale_y
            )
            return TrackingSnapshot(
                roi=mouth_roi,
                geometry=geom,
                inner_lip=inner_lip,
                from_mouth_landmarks=True,
                hand_blocking=hand_blocking,
                hand_quadrants=hand_q,
                hand_blocks_upper=hand_q.blocks_upper,
                hand_blocks_lower=hand_q.blocks_lower,
                pose_image_points=pose_pts,
            )

        fallback = self._roi_from_landmarks(
            landmarks,
            FACE_FALLBACK_LANDMARKS,
            inf_w,
            inf_h,
            scale_x,
            scale_y,
            width,
            height,
            min_span=20.0,
        )
        if fallback is None:
            return None

        hand_results = self._run_hands_on_crop(frame_bgr, fallback)
        hand_blocking, hand_q = self._detect_hand_blocking(
            fallback, None, geom, hand_results
        )
        pose_pts = PoseTracker.extract_image_points(
            landmarks, width, height, inf_w, inf_h, scale_x, scale_y
        )
        return TrackingSnapshot(
            roi=fallback,
            geometry=geom,
            inner_lip=None,
            from_mouth_landmarks=False,
            hand_blocking=hand_blocking,
            hand_quadrants=hand_q,
            hand_blocks_upper=hand_q.blocks_upper,
            hand_blocks_lower=hand_q.blocks_lower,
            pose_image_points=pose_pts,
        )

    @staticmethod
    def _geometry_from_landmarks(
        landmarks: object,
        inf_w: int,
        inf_h: int,
        scale_x: float,
        scale_y: float,
    ) -> MouthGeometry:
        def pt(idx: int) -> tuple[float, float]:
            lm = landmarks[idx]
            return lm.x * inf_w * scale_x, lm.y * inf_h * scale_y

        lx, _ = pt(LEFT_MOUTH_CORNER)
        rx, _ = pt(RIGHT_MOUTH_CORNER)
        _, uy = pt(13)
        _, ly = pt(14)
        nx, ny = pt(1)
        _, chin_y = pt(152)
        clx, _ = pt(234)
        crx, _ = pt(454)
        return MouthGeometry(
            corner_left_x=lx,
            corner_right_x=rx,
            upper_lip_y=uy,
            lower_lip_y=ly,
            nose_x=nx,
            nose_y=ny,
            chin_y=chin_y,
            cheek_left_x=clx,
            cheek_right_x=crx,
        )

    def get_light_target(self, frame_bgr: np.ndarray) -> Optional[MouthROI]:
        snap = self.analyze_frame(frame_bgr)
        return snap.roi if snap else None

    def _inner_lip_polygon(
        self,
        landmarks: object,
        inf_w: int,
        inf_h: int,
        scale_x: float,
        scale_y: float,
        width: int,
        height: int,
    ) -> Optional[InnerLipPolygon]:
        xs = np.array(
            [landmarks[i].x * inf_w * scale_x for i in INNER_LIP_LANDMARKS],
            dtype=np.float64,
        )
        ys = np.array(
            [landmarks[i].y * inf_h * scale_y for i in INNER_LIP_LANDMARKS],
            dtype=np.float64,
        )
        xs = np.clip(xs, 0, width - 1)
        ys = np.clip(ys, 0, height - 1)
        points = np.stack([xs, ys], axis=1).astype(np.int32)

        area = float(cv2.contourArea(points))
        if area < MIN_INNER_LIP_AREA:
            return None

        x_min = int(points[:, 0].min())
        y_min = int(points[:, 1].min())
        x_max = int(points[:, 0].max())
        y_max = int(points[:, 1].max())
        bw = max(1, x_max - x_min)
        bh = max(1, y_max - y_min)
        return InnerLipPolygon(points=points, bbox=(x_min, y_min, bw, bh))

    def _run_hands_on_crop(
        self,
        frame_bgr: np.ndarray,
        roi: Optional[MouthROI],
    ) -> Optional[object]:
        """Un único pase Hands sobre recorte facial."""
        if roi is None:
            return None

        height, width = frame_bgr.shape[:2]
        pad = max(12, int(roi.width * 0.45))
        x1 = int(np.clip(roi.x - pad, 0, width - 1))
        y1 = int(np.clip(roi.y - pad, 0, height - 1))
        x2 = int(np.clip(roi.x + roi.width + pad, x1 + 1, width))
        y2 = int(np.clip(roi.y + roi.height + pad, y1 + 1, height))
        crop = frame_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            return None

        crop_h, crop_w = crop.shape[:2]
        max_side = 320
        scale = 1.0
        infer = crop
        if max(crop_w, crop_h) > max_side:
            scale = max_side / float(max(crop_w, crop_h))
            infer = cv2.resize(
                crop,
                (max(1, int(crop_w * scale)), max(1, int(crop_h * scale))),
                interpolation=cv2.INTER_LINEAR,
            )

        rgb = cv2.cvtColor(infer, cv2.COLOR_BGR2RGB)
        results = self._hands.process(rgb)
        if not results.multi_hand_landmarks:
            return None
        return (results, x1, y1, scale, infer.shape[1], infer.shape[0])

    @staticmethod
    def _bbox_overlap(
        ax1: float, ay1: float, ax2: float, ay2: float,
        bx1: float, by1: float, bx2: float, by2: float,
    ) -> bool:
        return not (ax2 < bx1 or ax1 > bx2 or ay2 < by1 or ay1 > by2)

    @staticmethod
    def mouth_quadrant_split(
        inner_lip: Optional[InnerLipPolygon],
        geometry: MouthGeometry,
        roi: MouthROI,
    ) -> MouthQuadrantSplit:
        """
        Eje vertical = punto medio entre comisuras (61/291).
        Eje horizontal = entre labios sup./inf. (landmarks 13/14).
        """
        mid_x = (geometry.corner_left_x + geometry.corner_right_x) * 0.5
        arch_mid_y = (geometry.upper_lip_y + geometry.lower_lip_y) * 0.5
        if inner_lip is not None:
            lip_pts = inner_lip.points
            x1 = float(lip_pts[:, 0].min())
            x2 = float(lip_pts[:, 0].max())
            y1 = float(lip_pts[:, 1].min())
            y2 = float(lip_pts[:, 1].max())
        else:
            x1, y1 = float(roi.x), float(roi.y)
            x2, y2 = float(roi.x + roi.width), float(roi.y + roi.height)
        return MouthQuadrantSplit(mid_x, arch_mid_y, x1, y1, x2, y2)

    @staticmethod
    def classify_quadrant(px: float, py: float, split: MouthQuadrantSplit) -> str:
        """sup_izq = arriba-derecha pantalla (paciente izq.), sup_der = arriba-izq pantalla."""
        if py < split.arch_mid_y:
            return "sup_izq" if px >= split.mid_x else "sup_der"
        return "inf_izq" if px >= split.mid_x else "inf_der"

    @staticmethod
    def _point_inside_mouth(
        px: float,
        py: float,
        inner_lip: Optional[InnerLipPolygon],
        roi: MouthROI,
    ) -> bool:
        if inner_lip is not None:
            return (
                cv2.pointPolygonTest(inner_lip.points, (float(px), float(py)), False)
                >= 0
            )
        return (
            roi.x <= px <= roi.x + roi.width
            and roi.y <= py <= roi.y + roi.height
        )

    def _detect_hand_blocking(
        self,
        roi: MouthROI,
        inner_lip: Optional[InnerLipPolygon],
        geometry: MouthGeometry,
        hand_results: Optional[tuple],
    ) -> tuple[bool, QuadrantHandBlocks]:
        if hand_results is None:
            return False, QuadrantHandBlocks()

        results, crop_x, crop_y, scale, infer_w, infer_h = hand_results
        split = self.mouth_quadrant_split(inner_lip, geometry, roi)

        hand_blocking = False
        scores = {"sup_izq": 0, "sup_der": 0, "inf_izq": 0, "inf_der": 0}

        for hand_lms in results.multi_hand_landmarks:
            for idx, lm in enumerate(hand_lms.landmark):
                px = crop_x + (lm.x * infer_w) / scale
                py = crop_y + (lm.y * infer_h) / scale
                if not self._point_inside_mouth(px, py, inner_lip, roi):
                    continue

                hand_blocking = True
                q = self.classify_quadrant(px, py, split)
                weight = 1
                if idx in FINGER_TIP_INDICES:
                    weight = 3
                elif idx in FINGER_CONTACT_INDICES:
                    weight = 2
                scores[q] += weight

        thresh = 3
        block = QuadrantHandBlocks(
            sup_izq=scores["sup_izq"] >= thresh,
            sup_der=scores["sup_der"] >= thresh,
            inf_izq=scores["inf_izq"] >= thresh,
            inf_der=scores["inf_der"] >= thresh,
        )
        if block.any_blocked:
            hand_blocking = True

        return hand_blocking, block

    def _roi_from_landmarks(
        self,
        landmarks: object,
        indices: tuple[int, ...],
        inf_w: int,
        inf_h: int,
        scale_x: float,
        scale_y: float,
        width: int,
        height: int,
        min_span: float = 8.0,
    ) -> Optional[MouthROI]:
        xs = np.array([landmarks[i].x * inf_w for i in indices], dtype=np.float64)
        ys = np.array([landmarks[i].y * inf_h for i in indices], dtype=np.float64)

        xs *= scale_x
        ys *= scale_y

        center_x = float(xs.mean())
        center_y = float(ys.mean())

        x_min = float(xs.min())
        y_min = float(ys.min())
        x_max = float(xs.max())
        y_max = float(ys.max())

        w0 = x_max - x_min
        h0 = y_max - y_min
        if w0 < min_span or h0 < min_span:
            return None

        pad_x = self._padding_ratio * w0
        pad_y = self._padding_ratio * h0
        x_min -= pad_x
        y_min -= pad_y
        x_max += pad_x
        y_max += pad_y

        x_min_i = int(np.floor(np.clip(x_min, 0, width - 1)))
        y_min_i = int(np.floor(np.clip(y_min, 0, height - 1)))
        x_max_i = int(np.ceil(np.clip(x_max, 0, width - 1)))
        y_max_i = int(np.ceil(np.clip(y_max, 0, height - 1)))

        roi_width = x_max_i - x_min_i
        roi_height = y_max_i - y_min_i
        if roi_width < 1 or roi_height < 1:
            return None

        return MouthROI(
            center_x=center_x,
            center_y=center_y,
            width=roi_width,
            height=roi_height,
            x=x_min_i,
            y=y_min_i,
        )

    def close(self) -> None:
        self._mesh.close()
        self._hands.close()

    @staticmethod
    def _validate_frame(frame_bgr: np.ndarray) -> None:
        if frame_bgr is None:
            raise ValueError("El frame no puede ser None.")
        if frame_bgr.size == 0:
            raise ValueError("El frame está vacío (size == 0).")
        if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError("Se espera una imagen BGR con forma (H, W, 3).")

    def _prepare_inference_frame(
        self,
        frame_bgr: np.ndarray,
        width: int,
        height: int,
    ) -> tuple[np.ndarray, float, float]:
        if self._process_scale >= 1.0:
            return frame_bgr, 1.0, 1.0

        new_w = max(1, int(width * self._process_scale))
        new_h = max(1, int(height * self._process_scale))
        scaled = cv2.resize(
            frame_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR
        )
        scale_x = width / new_w
        scale_y = height / new_h
        return scaled, scale_x, scale_y


def draw_perception_debug(
    frame: np.ndarray,
    snapshot: TrackingSnapshot,
    *,
    show_teeth_mask: bool = False,
    teeth_overlay: Optional[np.ndarray] = None,
) -> None:
    """Overlay de depuración: polígono labio interior y estado HAND BLOCK."""
    if snapshot.inner_lip is not None:
        pts = snapshot.inner_lip.points.reshape(-1, 1, 2)
        cv2.polylines(frame, [pts], True, CYAN_DEBUG, 1, cv2.LINE_AA)
        split = BocaTracker.mouth_quadrant_split(
            snapshot.inner_lip, snapshot.geometry, snapshot.roi
        )
        mid_x = int(split.mid_x)
        mid_y = int(split.arch_mid_y)
        y1, y2 = int(split.y1), int(split.y2)
        x1, x2 = int(split.x1), int(split.x2)
        cv2.line(frame, (mid_x, y1), (mid_x, y2), (0, 140, 255), 1, cv2.LINE_AA)
        cv2.line(frame, (x1, mid_y), (x2, mid_y), (0, 140, 255), 1, cv2.LINE_AA)
        cv2.putText(
            frame, "SD", (x1 + 4, y1 + 14),
            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 140, 255), 1, cv2.LINE_AA,
        )
        cv2.putText(
            frame, "SI", (mid_x + 4, y1 + 14),
            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 140, 255), 1, cv2.LINE_AA,
        )
        cv2.putText(
            frame, "ID", (x1 + 4, mid_y + 14),
            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 140, 255), 1, cv2.LINE_AA,
        )
        cv2.putText(
            frame, "II", (mid_x + 4, mid_y + 14),
            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 140, 255), 1, cv2.LINE_AA,
        )

    if show_teeth_mask and teeth_overlay is not None and snapshot.inner_lip is not None:
        x, y, bw, bh = snapshot.inner_lip.bbox
        if (
            teeth_overlay.shape[0] == bh
            and teeth_overlay.shape[1] == bw
            and y + bh <= frame.shape[0]
            and x + bw <= frame.shape[1]
        ):
            green = np.zeros((bh, bw, 3), dtype=np.uint8)
            green[teeth_overlay > 0] = (0, 180, 0)
            roi = frame[y : y + bh, x : x + bw]
            cv2.addWeighted(green, 0.35, roi, 0.65, 0, roi)

    w = frame.shape[1]
    q = snapshot.hand_quadrants
    block_txt = "ON" if snapshot.hand_blocking else "OFF"
    quad_txt = (
        f"SI:{'X' if q.sup_izq else '-'} SD:{'X' if q.sup_der else '-'} "
        f"II:{'X' if q.inf_izq else '-'} ID:{'X' if q.inf_der else '-'}"
    )
    cv2.putText(
        frame,
        f"HAND {block_txt}  {quad_txt}",
        (max(8, w - 340), 24),
        cv2.FONT_HERSHEY_DUPLEX,
        0.45,
        (0, 200, 255) if snapshot.hand_blocking else (180, 180, 180),
        1,
        cv2.LINE_AA,
    )


CYAN_DEBUG = (255, 255, 0)
