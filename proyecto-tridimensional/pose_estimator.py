"""
BOA — Estimación de pose 3D de cabeza (Head Pose) vía solvePnP.

Modelo 3D genérico en mm + landmarks 2D de MediaPipe Face Mesh.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

# Índices MediaPipe Face Mesh (equivalentes al modelo 3D estándar)
POSE_LANDMARK_IDS: tuple[int, ...] = (1, 152, 33, 263, 61, 291)

# Modelo 3D genérico (mm): nariz, barbilla, ojos, comisuras boca
FACE_MODEL_3D_MM: np.ndarray = np.array(
    [
        (0.0, 0.0, 0.0),
        (0.0, -330.0, -65.0),
        (-225.0, 170.0, -135.0),
        (225.0, 170.0, -135.0),
        (-150.0, -150.0, -125.0),
        (150.0, -150.0, -125.0),
    ],
    dtype=np.float64,
)

AXIS_LENGTH_MM = 75.0


@dataclass(frozen=True)
class HeadPose:
    """Pose de cabeza respecto a la cámara."""

    pitch_deg: float
    yaw_deg: float
    roll_deg: float
    translation: Tuple[float, float, float]
    rvec: np.ndarray
    tvec: np.ndarray
    camera_matrix: np.ndarray
    dist_coeffs: np.ndarray
    nose_2d: Tuple[int, int]
    valid: bool = True


@dataclass(frozen=True)
class CameraIntrinsics:
    """Matriz intrínseca aproximada (centro óptico = centro imagen, f = ancho)."""

    matrix: np.ndarray
    dist_coeffs: np.ndarray
    width: int
    height: int


def build_camera_matrix(width: int, height: int) -> CameraIntrinsics:
    focal = float(width)
    cx = width * 0.5
    cy = height * 0.5
    matrix = np.array(
        [[focal, 0.0, cx], [0.0, focal, cy], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    dist = np.zeros((4, 1), dtype=np.float64)
    return CameraIntrinsics(matrix=matrix, dist_coeffs=dist, width=width, height=height)


def _landmarks_to_image_points(
    landmarks: object,
    indices: Tuple[int, ...],
    frame_width: int,
    frame_height: int,
    inf_width: int,
    inf_height: int,
    scale_x: float,
    scale_y: float,
) -> np.ndarray:
    pts = np.zeros((len(indices), 2), dtype=np.float64)
    for i, idx in enumerate(indices):
        lm = landmarks[idx]
        pts[i, 0] = lm.x * inf_width * scale_x
        pts[i, 1] = lm.y * inf_height * scale_y
    pts[:, 0] = np.clip(pts[:, 0], 0, frame_width - 1)
    pts[:, 1] = np.clip(pts[:, 1], 0, frame_height - 1)
    return pts


def _rotation_matrix_to_euler_deg(rotation: np.ndarray) -> Tuple[float, float, float]:
    """Convención Y-X-Z (pitch, yaw, roll) en grados."""
    sy = math.sqrt(rotation[0, 0] ** 2 + rotation[1, 0] ** 2)
    singular = sy < 1e-6
    if not singular:
        pitch = math.atan2(rotation[2, 1], rotation[2, 2])
        yaw = math.atan2(-rotation[2, 0], sy)
        roll = math.atan2(rotation[1, 0], rotation[0, 0])
    else:
        pitch = math.atan2(-rotation[1, 2], rotation[1, 1])
        yaw = math.atan2(-rotation[2, 0], sy)
        roll = 0.0
    return (
        math.degrees(pitch),
        math.degrees(yaw),
        math.degrees(roll),
    )


class PoseTracker:
    """Estima pitch/yaw/roll y traslación con cv2.solvePnP."""

    def __init__(self, ema_alpha: float = 0.35) -> None:
        self._ema = ema_alpha
        self._smooth: Optional[HeadPose] = None

    @staticmethod
    def extract_image_points(
        landmarks: object,
        frame_width: int,
        frame_height: int,
        inf_width: int,
        inf_height: int,
        scale_x: float = 1.0,
        scale_y: float = 1.0,
    ) -> np.ndarray:
        return _landmarks_to_image_points(
            landmarks,
            POSE_LANDMARK_IDS,
            frame_width,
            frame_height,
            inf_width,
            inf_height,
            scale_x,
            scale_y,
        )

    def estimate(
        self,
        image_points: np.ndarray,
        frame_width: int,
        frame_height: int,
    ) -> HeadPose:
        cam = build_camera_matrix(frame_width, frame_height)
        invalid = HeadPose(
            pitch_deg=0.0,
            yaw_deg=0.0,
            roll_deg=0.0,
            translation=(0.0, 0.0, 0.0),
            rvec=np.zeros((3, 1), dtype=np.float64),
            tvec=np.zeros((3, 1), dtype=np.float64),
            camera_matrix=cam.matrix,
            dist_coeffs=cam.dist_coeffs,
            nose_2d=(frame_width // 2, frame_height // 2),
            valid=False,
        )
        if image_points.shape[0] < 4:
            return invalid

        object_points = FACE_MODEL_3D_MM.reshape(-1, 1, 3)
        image_pts = image_points.reshape(-1, 1, 2).astype(np.float64)

        ok, rvec, tvec = cv2.solvePnP(
            object_points,
            image_pts,
            cam.matrix,
            cam.dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok:
            return invalid

        rotation, _ = cv2.Rodrigues(rvec)
        pitch, yaw, roll = _rotation_matrix_to_euler_deg(rotation)
        tx, ty, tz = float(tvec[0]), float(tvec[1]), float(tvec[2])
        nose = (int(image_points[0, 0]), int(image_points[0, 1]))

        pose = HeadPose(
            pitch_deg=pitch,
            yaw_deg=yaw,
            roll_deg=roll,
            translation=(tx, ty, tz),
            rvec=rvec,
            tvec=tvec,
            camera_matrix=cam.matrix,
            dist_coeffs=cam.dist_coeffs,
            nose_2d=nose,
            valid=True,
        )
        return self._smooth_pose(pose)

    def estimate_from_landmarks(
        self,
        landmarks: object,
        frame_width: int,
        frame_height: int,
        inf_width: int,
        inf_height: int,
        scale_x: float = 1.0,
        scale_y: float = 1.0,
    ) -> HeadPose:
        pts = self.extract_image_points(
            landmarks, frame_width, frame_height, inf_width, inf_height, scale_x, scale_y
        )
        return self.estimate(pts, frame_width, frame_height)

    def _smooth_pose(self, pose: HeadPose) -> HeadPose:
        if not pose.valid:
            return pose
        if self._smooth is None or not self._smooth.valid:
            self._smooth = pose
            return pose

        a = self._ema
        pitch = a * self._smooth.pitch_deg + (1.0 - a) * pose.pitch_deg
        yaw = a * self._smooth.yaw_deg + (1.0 - a) * pose.yaw_deg
        roll = a * self._smooth.roll_deg + (1.0 - a) * pose.roll_deg
        t = tuple(
            a * self._smooth.translation[i] + (1.0 - a) * pose.translation[i]
            for i in range(3)
        )
        self._smooth = HeadPose(
            pitch_deg=pitch,
            yaw_deg=yaw,
            roll_deg=roll,
            translation=t,
            rvec=pose.rvec,
            tvec=pose.tvec,
            camera_matrix=pose.camera_matrix,
            dist_coeffs=pose.dist_coeffs,
            nose_2d=pose.nose_2d,
            valid=True,
        )
        return self._smooth

    def reset(self) -> None:
        self._smooth = None


def draw_pose_axes(
    frame: np.ndarray,
    pose: HeadPose,
    axis_length_mm: float = AXIS_LENGTH_MM,
) -> None:
    """Dibuja ejes X (azul), Y (verde), Z (rojo) proyectados en la nariz."""
    if not pose.valid:
        return

    axis_3d = np.float32(
        [
            [0.0, 0.0, 0.0],
            [axis_length_mm, 0.0, 0.0],
            [0.0, axis_length_mm, 0.0],
            [0.0, 0.0, axis_length_mm],
        ]
    )
    imgpts, _ = cv2.projectPoints(
        axis_3d,
        pose.rvec,
        pose.tvec,
        pose.camera_matrix,
        pose.dist_coeffs,
    )
    imgpts = imgpts.reshape(-1, 2).astype(int)
    origin = tuple(imgpts[0])
    # BGR equivalente a RGB: X rojo, Y verde, Z azul
    cv2.line(frame, origin, tuple(imgpts[1]), (0, 0, 255), 2, cv2.LINE_AA)
    cv2.line(frame, origin, tuple(imgpts[2]), (0, 255, 0), 2, cv2.LINE_AA)
    cv2.line(frame, origin, tuple(imgpts[3]), (255, 0, 0), 2, cv2.LINE_AA)
