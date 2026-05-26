#!/usr/bin/env python3
"""
BOA — Boca Optical Assistant | Capas 1 y 4.

Captura espejada, percepción, iluminación dental, panel de paciente
(niño / adulto / abuelo) y registro de sesión clínica.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from typing import Literal, Optional, Tuple

import cv2
import numpy as np

from dental_zones import (
    DentalZoneAnalyzer,
    DentalZoneInfo,
    apply_temporal_to_zone,
    dental_quadrant_telemetry,
    draw_right_sidebar,
    draw_zone_banner,
    zone_from_yolo_fdi,
)
from illuminator import DentalLight
from patient_profile import profile_from_index
from perception import BocaTracker, MouthROI, TrackingSnapshot, draw_perception_debug
from pose_estimator import HeadPose, PoseTracker, draw_pose_axes
from session_log import SessionRecorder
from telemetry_server import BoaTelemetryServer, TelemetryPayload
from yolo_teeth import YOLOToothDetector

MAIN_WINDOW = "BOA - Boca Optical Assistant"

FPS_SMOOTHING = 0.9
TARGET_FPS = 30.0
FRAME_INTERVAL = 1.0 / TARGET_FPS
VIDEO_WIDTH = 640
SIDEBAR_WIDTH = 220
CANVAS_WIDTH = VIDEO_WIDTH + SIDEBAR_WIDTH

ROI_COLOR = (0, 220, 0)
ROI_HOLD_COLOR = (0, 180, 255)
CYAN_BGR = (255, 255, 0)
WHITE_BGR = (255, 255, 255)
HUD_PANEL_COLOR = (20, 20, 20)

OFFSET_TRACKBAR_DEFAULT = 100
OFFSET_TRACKBAR_MAX = 200

TrackStatus = Literal["OK", "HOLD", "LOSS"]


def _noop_trackbar(_: int) -> None:
    """Callback vacío para createTrackbar."""


def simulated_lux(brightness: int) -> float:
    return 800.0 + brightness * 120.0


@dataclass
class StabilizedTarget:
    center: Tuple[float, float]
    roi: Optional[MouthROI]
    status: TrackStatus


class ZoneStabilizer:
    def __init__(self) -> None:
        self._last_zone: Optional[DentalZoneInfo] = None

    def update(
        self,
        zone: Optional[DentalZoneInfo],
        tracking_status: TrackStatus,
    ) -> Optional[DentalZoneInfo]:
        if zone is not None and zone.zone_id != "UNKNOWN":
            self._last_zone = zone
            return zone
        if tracking_status == "HOLD" and self._last_zone is not None:
            return self._last_zone
        if tracking_status == "LOSS":
            self._last_zone = None
        return None


class LightTargetStabilizer:
    def __init__(
        self,
        ema_alpha: float = 0.42,
        hold_max_frames: int = 90,
    ) -> None:
        self._ema = ema_alpha
        self._hold_max = hold_max_frames
        self._cx: Optional[float] = None
        self._cy: Optional[float] = None
        self._last_roi: Optional[MouthROI] = None
        self._lost_frames = 0

    def update(self, roi: Optional[MouthROI]) -> StabilizedTarget:
        if roi is not None:
            self._lost_frames = 0
            if self._cx is None:
                self._cx, self._cy = roi.center_x, roi.center_y
            else:
                self._cx = self._ema * self._cx + (1.0 - self._ema) * roi.center_x
                self._cy = self._ema * self._cy + (1.0 - self._ema) * roi.center_y
            self._last_roi = roi
            return StabilizedTarget(
                center=(self._cx, self._cy), roi=roi, status="OK",
            )

        self._lost_frames += 1
        if (
            self._cx is not None
            and self._cy is not None
            and self._lost_frames <= self._hold_max
        ):
            return StabilizedTarget(
                center=(self._cx, self._cy),
                roi=self._last_roi,
                status="HOLD",
            )

        self._cx = None
        self._cy = None
        self._last_roi = None
        return StabilizedTarget(center=(0.0, 0.0), roi=None, status="LOSS")


def create_trackbars_on_main_window() -> None:
    cv2.namedWindow(MAIN_WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(MAIN_WINDOW, CANVAS_WIDTH, 560)

    cv2.createTrackbar("Brillo", MAIN_WINDOW, 40, 100, _noop_trackbar)
    cv2.createTrackbar("Radio", MAIN_WINDOW, 160, 300, _noop_trackbar)
    cv2.createTrackbar("Suavizado", MAIN_WINDOW, 25, 100, _noop_trackbar)
    cv2.createTrackbar(
        "Offset Vertical",
        MAIN_WINDOW,
        OFFSET_TRACKBAR_DEFAULT,
        OFFSET_TRACKBAR_MAX,
        _noop_trackbar,
    )
    cv2.createTrackbar("Sector", MAIN_WINDOW, 0, 6, _noop_trackbar)
    cv2.createTrackbar("Debug", MAIN_WINDOW, 0, 1, _noop_trackbar)
    cv2.createTrackbar("Paciente", MAIN_WINDOW, 1, 2, _noop_trackbar)
    # 0 = HSV (sin modelo), 1 = YOLO (requiere models/modelo_dientes.pt)
    cv2.createTrackbar("Deteccion", MAIN_WINDOW, 0, 1, _noop_trackbar)


def read_light_params() -> dict[str, float]:
    brightness = cv2.getTrackbarPos("Brillo", MAIN_WINDOW)
    radius = max(50, cv2.getTrackbarPos("Radio", MAIN_WINDOW))
    smoothness = cv2.getTrackbarPos("Suavizado", MAIN_WINDOW)
    offset_pos = cv2.getTrackbarPos("Offset Vertical", MAIN_WINDOW)
    v_offset = float(offset_pos - OFFSET_TRACKBAR_DEFAULT)

    return {
        "brightness": float(brightness),
        "radius": float(radius),
        "smoothness": float(smoothness),
        "v_offset": v_offset,
    }


def draw_status_panel(
    frame: np.ndarray,
    fps: float,
    status: TrackStatus,
    lux: float,
    session_sec: float,
    zone: Optional[DentalZoneInfo],
    pose: Optional[HeadPose] = None,
) -> None:
    """HUD unificado: evita solapamiento entre Tiempo, pose y DIENTES."""
    panel_bottom = 180 if pose is not None and pose.valid else 132
    overlay = frame.copy()
    cv2.rectangle(
        overlay, (8, 8), (min(430, VIDEO_WIDTH - 8), panel_bottom), HUD_PANEL_COLOR, -1,
    )
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    if status == "OK":
        track_label, track_color = "TRACK: BOCA OK", CYAN_BGR
    elif status == "HOLD":
        track_label, track_color = "TRACK: HOLD", (0, 200, 255)
    else:
        track_label, track_color = "TRACK: LOSS", (80, 80, 255)

    lines: list[tuple[str, tuple[int, int, int], float, int]] = [
        (f"FPS: {fps:.1f}", WHITE_BGR, 0.55, 28),
        (track_label, track_color, 0.55, 52),
        (f"LUX: {lux:.0f}", CYAN_BGR, 0.6, 76),
        (f"Tiempo: {session_sec:.0f}s", (180, 220, 255), 0.5, 100),
    ]
    zone_y = 124
    if pose is not None and pose.valid:
        lines.append(
            (
                f"Pitch:{pose.pitch_deg:+.0f} Yaw:{pose.yaw_deg:+.0f} Roll:{pose.roll_deg:+.0f}",
                (200, 255, 200),
                0.48,
                124,
            ),
        )
        zone_y = 148

    for text, color, scale, y in lines:
        cv2.putText(
            frame, text, (16, y), cv2.FONT_HERSHEY_DUPLEX, scale, color, 1, cv2.LINE_AA,
        )

    if zone is not None and zone.fdi_active and zone.confidence < 0.99:
        conf_y = zone_y + 24
        cv2.putText(
            frame,
            f"Conf: {int(zone.confidence * 100)}% ({len(zone.fdi_active)} dientes)",
            (16, conf_y),
            cv2.FONT_HERSHEY_DUPLEX,
            0.48,
            (255, 220, 120),
            1,
            cv2.LINE_AA,
        )

    draw_zone_banner(frame, zone, text_y=zone_y)


def draw_roi_overlay(frame: np.ndarray, roi: MouthROI, holding: bool) -> None:
    color = ROI_HOLD_COLOR if holding else ROI_COLOR
    cv2.rectangle(
        frame,
        (roi.x, roi.y),
        (roi.x + roi.width, roi.y + roi.height),
        color,
        1,
        cv2.LINE_AA,
    )


def compose_canvas(video: np.ndarray) -> np.ndarray:
    h = video.shape[0]
    canvas = np.zeros((h, CANVAS_WIDTH, 3), dtype=np.uint8)
    canvas[:, :VIDEO_WIDTH] = video
    return canvas


def main() -> int:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print(
            "Error: no se pudo abrir la webcam.\n"
            "macOS: Privacidad -> Camara -> Terminal o Cursor.",
            file=sys.stderr,
        )
        return 1

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, VIDEO_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)

    create_trackbars_on_main_window()

    tracker = BocaTracker()
    dental_light = DentalLight()
    stabilizer = LightTargetStabilizer(ema_alpha=0.42, hold_max_frames=90)
    zone_analyzer = DentalZoneAnalyzer(ema_alpha=0.45)
    zone_stabilizer = ZoneStabilizer()
    yolo_detector = YOLOToothDetector.try_load()
    if yolo_detector is not None:
        print(f"YOLO activo: {yolo_detector.model_path}")
        print(f"  Clases: {list(yolo_detector.class_names.values())}")
        cv2.setTrackbarPos("Deteccion", MAIN_WINDOW, 1)
    else:
        print(
            "YOLO no encontrado (models/modelo_dientes.pt). "
            "Usando deteccion HSV. Ver models/README.md"
        )
    session = SessionRecorder()
    pose_tracker = PoseTracker(ema_alpha=0.35)
    telemetry = BoaTelemetryServer(host="127.0.0.1", port=8765)
    if telemetry.start():
        print(f"Telemetria WebSocket: {telemetry.url}")
    fps_display = 0.0
    last_snapshot: Optional[TrackingSnapshot] = None
    head_pose: Optional[HeadPose] = None
    flash_msg = ""
    flash_until = 0.0
    last_patient_idx = cv2.getTrackbarPos("Paciente", MAIN_WINDOW)

    print(f"Registro de sesion: {session.session_path}")

    try:
        while True:
            loop_start = time.perf_counter()

            ok, frame = cap.read()
            if not ok or frame is None:
                print("Error: fallo al leer frame.", file=sys.stderr)
                break

            frame = cv2.flip(frame, 1)
            if frame.shape[1] != VIDEO_WIDTH:
                frame = cv2.resize(frame, (VIDEO_WIDTH, frame.shape[0]))

            t0 = time.perf_counter()
            params = read_light_params()
            patient_idx = cv2.getTrackbarPos("Paciente", MAIN_WINDOW)
            if patient_idx != last_patient_idx:
                zone_analyzer.reset()
                last_patient_idx = patient_idx
            profile = profile_from_index(patient_idx)

            snapshot = tracker.analyze_frame(frame)
            raw_roi = snapshot.roi if snapshot else None
            target = stabilizer.update(raw_roi)

            if snapshot is not None:
                last_snapshot = snapshot

            frame_h, frame_w = frame.shape[:2]
            pose_source = snapshot if snapshot is not None else last_snapshot
            if pose_source is not None and pose_source.pose_image_points is not None:
                head_pose = pose_tracker.estimate(
                    pose_source.pose_image_points, frame_w, frame_h,
                )
            elif target.status == "LOSS":
                pose_tracker.reset()
                head_pose = None

            focus_x, focus_y = target.center
            if target.status != "LOSS":
                focus_y += params["v_offset"]

            dental_zone: Optional[DentalZoneInfo] = None
            geom_source = snapshot if snapshot else last_snapshot
            sector_manual = cv2.getTrackbarPos("Sector", MAIN_WINDOW)
            use_yolo = False
            if (
                yolo_detector is not None
                and cv2.getTrackbarPos("Deteccion", MAIN_WINDOW) == 1
            ):
                use_yolo = True
            yolo_detections = []
            if (
                target.status != "LOSS"
                and geom_source is not None
                and target.roi is not None
            ):
                if use_yolo:
                    yolo_detections = yolo_detector.predict(frame)
                    yolo_detections = YOLOToothDetector.filter_inside_mouth(
                        yolo_detections,
                        geom_source.inner_lip,
                        roi=geom_source.roi,
                    )
                    fdi_yolo = yolo_detector.build_fdi_active(
                        yolo_detections,
                        profile,
                        geom_source.geometry,
                        geom_source.inner_lip,
                        geom_source.roi,
                        geom_source.hand_quadrants,
                    )
                    yaw_deg = 0.0
                    if geom_source.geometry is not None:
                        from dental_zones import _estimate_yaw

                        _, yaw_deg = _estimate_yaw(geom_source.geometry)
                    raw_zone = zone_from_yolo_fdi(
                        fdi_yolo,
                        profile,
                        geom_source.hand_quadrants,
                        hand_blocking=geom_source.hand_blocking,
                        yaw_deg=yaw_deg,
                        n_detections=len(yolo_detections),
                    )
                    dental_zone = apply_temporal_to_zone(
                        zone_analyzer.tooth_buffer,
                        raw_zone,
                        observed=set(fdi_yolo),
                        grid=zone_analyzer.last_quadrant_grid,
                        hq=geom_source.hand_quadrants,
                    )
                else:
                    dental_zone = zone_analyzer.analyze(
                        frame,
                        geom_source.geometry,
                        geom_source.inner_lip,
                        manual_index=sector_manual,
                        hand_blocking=geom_source.hand_blocking,
                        hand_quadrants=geom_source.hand_quadrants,
                        hand_blocks_upper=geom_source.hand_blocks_upper,
                        hand_blocks_lower=geom_source.hand_blocks_lower,
                        patient_profile=profile,
                    )
            display_zone = zone_stabilizer.update(dental_zone, target.status)

            if display_zone is not None:
                session.update_zone(
                    profile.label,
                    display_zone.label,
                    display_zone.fdi_active,
                    display_zone.confidence,
                    quadrant_evidence=display_zone.quadrant_evidence,
                )

            center = target.center if target.status != "LOSS" else None
            video_out = dental_light.apply_lighting(frame, center, params)

            if target.roi is not None:
                draw_roi_overlay(video_out, target.roi, holding=target.status == "HOLD")

            if head_pose is not None and head_pose.valid:
                draw_pose_axes(video_out, head_pose)

            if use_yolo and yolo_detections:
                yolo_detector.draw_detections(video_out, yolo_detections)

            debug_on = cv2.getTrackbarPos("Debug", MAIN_WINDOW) == 1
            if debug_on and geom_source is not None:
                draw_perception_debug(
                    video_out,
                    geom_source,
                    show_teeth_mask=True,
                    teeth_overlay=zone_analyzer.last_teeth_debug_mask,
                )
                grid = zone_analyzer.last_quadrant_grid
                if grid is not None:
                    quad_dbg = (
                        f"SD:{grid['sup_der'].bright_frac:.2f} "
                        f"SI:{grid['sup_izq'].bright_frac:.2f} "
                        f"ID:{grid['inf_der'].bright_frac:.2f} "
                        f"II:{grid['inf_izq'].bright_frac:.2f}"
                    )
                    cv2.putText(
                        video_out,
                        quad_dbg,
                        (16, video_out.shape[0] - 12),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.42,
                        (0, 220, 255),
                        1,
                        cv2.LINE_AA,
                    )

            elapsed_sec = session.elapsed_sec()
            lux = simulated_lux(int(params["brightness"]))
            det_mode = "YOLO" if use_yolo else "HSV"
            draw_status_panel(
                video_out,
                fps_display,
                target.status,
                lux,
                elapsed_sec,
                display_zone,
                pose=head_pose,
            )
            cv2.putText(
                video_out,
                f"Det: {det_mode}",
                (16, 152),
                cv2.FONT_HERSHEY_DUPLEX,
                0.45,
                (255, 200, 100) if use_yolo else (140, 140, 140),
                1,
                cv2.LINE_AA,
            )

            if geom_source is not None:
                zone_for_telemetry = display_zone if display_zone is not None else dental_zone
                ul, ur, ll, lr = dental_quadrant_telemetry(
                    zone_for_telemetry,
                    geom_source.hand_quadrants,
                    profile,
                )
                pitch = head_pose.pitch_deg if head_pose and head_pose.valid else 0.0
                yaw = head_pose.yaw_deg if head_pose and head_pose.valid else 0.0
                roll = head_pose.roll_deg if head_pose and head_pose.valid else 0.0
                tel_zone = zone_for_telemetry
                tel_conf = tel_zone.confidence if tel_zone else 0.0
                tel_fdi = tel_zone.fdi_active if tel_zone else ()
                tel_ev = tel_zone.quadrant_evidence if tel_zone else {}
                telemetry.publish(
                    TelemetryPayload(
                        pitch=pitch,
                        yaw=yaw,
                        roll=roll,
                        upper_left=ul,
                        upper_right=ur,
                        lower_left=ll,
                        lower_right=lr,
                        hand_block=geom_source.hand_blocking,
                        profile_id=profile.profile_id,
                        confidence=tel_conf,
                        fdi_active=tel_fdi,
                        quadrant_evidence=dict(tel_ev),
                    ),
                )

            output = compose_canvas(video_out)
            draw_right_sidebar(
                output,
                display_zone,
                profile,
                patient_idx,
                elapsed_sec,
                VIDEO_WIDTH,
            )

            if time.perf_counter() < flash_until:
                cv2.putText(
                    output,
                    flash_msg,
                    (VIDEO_WIDTH // 2 - 120, 30),
                    cv2.FONT_HERSHEY_DUPLEX,
                    0.55,
                    (0, 255, 120),
                    2,
                    cv2.LINE_AA,
                )

            cv2.imshow(MAIN_WINDOW, output)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("s"), ord("S")):
                path = session.save_snapshot(
                    output,
                    profile.label,
                    display_zone.label if display_zone else "sin_zona",
                )
                flash_msg = f"Captura: {path.name}"
                flash_until = time.perf_counter() + 2.0
                print(f"Guardado: {path}")

            elapsed_proc = time.perf_counter() - t0
            if elapsed_proc > 0:
                instant_fps = 1.0 / elapsed_proc
                fps_display = (
                    FPS_SMOOTHING * fps_display
                    + (1.0 - FPS_SMOOTHING) * instant_fps
                )

            loop_elapsed = time.perf_counter() - loop_start
            if loop_elapsed < FRAME_INTERVAL:
                time.sleep(FRAME_INTERVAL - loop_elapsed)

    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        tracker.close()
        cv2.destroyAllWindows()
        telemetry.stop(timeout=2.0)

    return 0


if __name__ == "__main__":
    sys.exit(main())
