"""
BOA — Clasificación de zona dental y odontograma HUD.

Detección positiva: máscara del labio interior + blanco relativo HSV.
Bloqueo por oclusión: solo flags geométricos desde perception (mano).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, Optional, Set, Tuple

import cv2
import numpy as np

from patient_profile import PatientProfile, PROFILE_ADULTO
from temporal_fdi import TemporalToothBuffer
from perception import (
    BocaTracker,
    InnerLipPolygon,
    MouthGeometry,
    MouthROI,
    QuadrantHandBlocks,
)

UPPER_FDI: tuple[int, ...] = (18, 17, 16, 15, 14, 13, 12, 11, 21, 22, 23, 24, 25, 26, 27, 28)
LOWER_FDI: tuple[int, ...] = (48, 47, 46, 45, 44, 43, 42, 41, 31, 32, 33, 34, 35, 36, 37, 38)

ANT_SUP = (13, 12, 11, 21, 22, 23)
ANT_INF = (33, 32, 31, 41, 42, 43)
POST_DER_SUP = (18, 17, 16, 15, 14)
POST_DER_INF = (48, 47, 46, 45, 44)
POST_IZQ_SUP = (28, 27, 26, 25, 24)
POST_IZQ_INF = (38, 37, 36, 35, 34)

# Cuadrantes FDI (vista espejo del paciente en pantalla)
QUAD_SUP_IZQ = (21, 22, 23, 24, 25, 26, 27, 28)
QUAD_SUP_DER = (11, 12, 13, 14, 15, 16, 17, 18)
QUAD_INF_IZQ = (31, 32, 33, 34, 35, 36, 37, 38)
QUAD_INF_DER = (41, 42, 43, 44, 45, 46, 47, 48)
QUADRANT_KEYS = ("sup_izq", "sup_der", "inf_izq", "inf_der")

HIGHLIGHT_BGR = (200, 170, 60)
TOOTH_IDLE_BGR = (70, 70, 70)
TOOTH_TEXT_BGR = (200, 200, 200)
PANEL_BG = (35, 35, 35)
CYAN_BGR = (255, 255, 0)

MAR_CLOSED = 0.14
MAR_OPEN = 0.18
MAR_WIDE_OPEN = 0.24
PROFILE_YAW_DEG = 22.0
BRIGHT_QUADRANT_MIN = 0.038
BRIGHT_QUADRANT_FULL = 0.09  # evidencia alta → arcada completa del cuadrante
BRIGHT_ARCH_MEAN_MIN = 0.04
EVIDENCE_PER_TOOTH = 0.011  # menor = más dientes por cuadrante (antes 0.02)
MIN_TEETH_OPEN_QUADRANT = 4  # mínimo con MAR >= MAR_OPEN
MIN_TEETH_WIDE_QUADRANT = 6  # mínimo con boca muy abierta
HSV_DELTA_V = 18
HSV_S_MAX = 80
HSV_V_MIN_ABSOLUTE = 90  # Umbral absoluto: si es muy oscuro (ej. tela negra), no es diente

MANUAL_ZONES: tuple[tuple[str, str, tuple[int, ...]], ...] = (
    ("AUTO", "Automatico", ()),
    ("ANT_SUP", "Dientes frontales sup. (11-22)", ANT_SUP),
    ("ANT_INF", "Dientes frontales inf. (31-42)", ANT_INF),
    ("POST_DER_SUP", "Muelas posteriores der. (14-18)", POST_DER_SUP),
    ("POST_DER_INF", "Muelas posteriores der. (44-48)", POST_DER_INF),
    ("POST_IZQ_SUP", "Muelas posteriores izq. (24-28)", POST_IZQ_SUP),
    ("POST_IZQ_INF", "Muelas posteriores izq. (34-38)", POST_IZQ_INF),
)


@dataclass(frozen=True)
class GridCell:
    bright_frac: float


@dataclass(frozen=True)
class DentalZoneInfo:
    zone_id: str
    label: str
    arch: str
    side: str
    fdi_active: tuple[int, ...]
    confidence: float
    yaw_deg: float = 0.0
    mouth_open: bool = False
    quadrant_evidence: Dict[str, float] = field(default_factory=dict)
    fdi_confidence: tuple[tuple[int, float], ...] = ()


class DentalZoneAnalyzer:
    """Estimación FDI por polígono labial y brillo HSV relativo."""

    def __init__(
        self,
        ema_alpha: float = 0.35,
        temporal_window: int = 7,
        temporal_activation_ratio: float = 0.55,
    ) -> None:
        self._ema = ema_alpha
        self._smooth_mar: Optional[float] = None
        self._smooth_upper_bright: Optional[float] = None
        self._smooth_lower_bright: Optional[float] = None
        self._last_teeth_debug: Optional[np.ndarray] = None
        self._last_grid: Optional[Dict[str, GridCell]] = None
        self._tooth_buffer = TemporalToothBuffer(
            window=temporal_window,
            activation_ratio=temporal_activation_ratio,
        )

    @property
    def tooth_buffer(self) -> TemporalToothBuffer:
        return self._tooth_buffer

    @property
    def last_teeth_debug_mask(self) -> Optional[np.ndarray]:
        """Máscara local de píxeles diente (solo en bbox del labio) para overlay debug."""
        return self._last_teeth_debug

    @property
    def last_quadrant_grid(self) -> Optional[Dict[str, GridCell]]:
        return self._last_grid

    def analyze(
        self,
        frame_bgr: np.ndarray,
        geometry: MouthGeometry,
        inner_lip: Optional[InnerLipPolygon],
        manual_index: int = 0,
        hand_blocking: bool = False,
        hand_quadrants: Optional[QuadrantHandBlocks] = None,
        hand_blocks_upper: bool = False,
        hand_blocks_lower: bool = False,
        patient_profile: Optional[PatientProfile] = None,
    ) -> DentalZoneInfo:
        hq = hand_quadrants or QuadrantHandBlocks()
        profile = patient_profile or PROFILE_ADULTO
        self._last_teeth_debug = None

        if manual_index > 0 and manual_index < len(MANUAL_ZONES):
            zid, label, fdi = MANUAL_ZONES[manual_index]
            return DentalZoneInfo(
                zone_id=zid,
                label=label,
                arch="MANUAL",
                side="MANUAL",
                fdi_active=fdi,
                confidence=1.0,
                mouth_open=True,
            )

        mouth_w = geometry.corner_right_x - geometry.corner_left_x
        if mouth_w < 8.0:
            return _unknown_zone()

        mar_raw = _mouth_aspect_ratio(geometry)
        if self._smooth_mar is None:
            self._smooth_mar = mar_raw
        else:
            self._smooth_mar = self._ema * self._smooth_mar + (1.0 - self._ema) * mar_raw
        mar = self._smooth_mar

        yaw_norm, yaw_deg = _estimate_yaw(geometry)

        if mar < MAR_CLOSED:
            return self._apply_temporal(
                set(),
                DentalZoneInfo(
                    zone_id="CLOSED",
                    label="Boca cerrada (0 dientes)",
                    arch="NINGUNA",
                    side="CLOSED",
                    fdi_active=(),
                    confidence=0.95,
                    yaw_deg=yaw_deg,
                    mouth_open=False,
                ),
            )

        if inner_lip is None:
            if hand_blocking:
                return self._apply_temporal(
                    set(),
                    DentalZoneInfo(
                        zone_id="HAND_BLOCK",
                        label="Boca obstruida (mano)",
                        arch="NINGUNA",
                        side="BLOCKED",
                        fdi_active=(),
                        confidence=0.5,
                        yaw_deg=yaw_deg,
                        mouth_open=mar >= MAR_OPEN,
                    ),
                )
            return self._apply_temporal(
                set(),
                DentalZoneInfo(
                    zone_id="OPEN_LOW_VIS",
                    label="Boca abierta (sin poligono labial)",
                    arch="MIXTA",
                    side="ANTERIOR",
                    fdi_active=(),
                    confidence=0.3,
                    yaw_deg=yaw_deg,
                    mouth_open=True,
                ),
            )

        grid, upper_bright, lower_bright, teeth_local = _mouth_quadrants_from_inner_lip(
            frame_bgr, inner_lip, geometry
        )
        self._last_teeth_debug = teeth_local
        self._last_grid = grid

        if self._smooth_upper_bright is None:
            self._smooth_upper_bright = upper_bright
            self._smooth_lower_bright = lower_bright
        else:
            self._smooth_upper_bright = (
                self._ema * self._smooth_upper_bright + (1.0 - self._ema) * upper_bright
            )
            self._smooth_lower_bright = (
                self._ema * self._smooth_lower_bright + (1.0 - self._ema) * lower_bright
            )

        upper_bright = self._smooth_upper_bright
        lower_bright = self._smooth_lower_bright

        if abs(yaw_deg) >= PROFILE_YAW_DEG:
            return self._profile_zone(
                yaw_deg,
                yaw_norm,
                upper_bright,
                lower_bright,
                hq,
                grid,
                mar,
            )

        if mar < MAR_OPEN:
            return self._apply_temporal(
                set(),
                DentalZoneInfo(
                    zone_id="CLOSED",
                    label="Boca cerrada (0 dientes)",
                    arch="NINGUNA",
                    side="CLOSED",
                    fdi_active=(),
                    confidence=0.85,
                    yaw_deg=yaw_deg,
                    mouth_open=False,
                ),
                grid=grid,
            )

        return self._frontal_open_zone(
            mar,
            yaw_deg,
            grid,
            upper_bright,
            lower_bright,
            hand_blocking,
            hq,
            profile,
            hand_blocks_upper=hand_blocks_upper,
            hand_blocks_lower=hand_blocks_lower,
        )

    def _profile_zone(
        self,
        yaw_deg: float,
        yaw_norm: float,
        upper_bright: float,
        lower_bright: float,
        hq: QuadrantHandBlocks,
        grid: Dict[str, GridCell],
        mar: float,
    ) -> DentalZoneInfo:
        observed = _profile_observed_fdi(yaw_deg, upper_bright, lower_bright, hq)
        if yaw_deg < 0:
            side = "POSTERIOR_DER"
            label = "Perfil: muelas posteriores der."
        else:
            side = "POSTERIOR_IZQ"
            label = "Perfil: muelas posteriores izq."
        if not observed:
            label = "Perfil: sin evidencia dental"

        base_conf = 0.6 + 0.4 * min(abs(yaw_norm), 1.0)
        base = DentalZoneInfo(
            zone_id=f"PROFILE_{side}",
            label=label,
            arch="PERFIL",
            side=side,
            fdi_active=(),
            confidence=float(np.clip(base_conf, 0.0, 1.0)),
            yaw_deg=yaw_deg,
            mouth_open=True,
        )
        return self._apply_temporal(observed, base, grid=grid, hq=hq, mar=mar)

    def _frontal_open_zone(
        self,
        mar: float,
        yaw_deg: float,
        grid: Dict[str, GridCell],
        upper_bright: float,
        lower_bright: float,
        hand_blocking: bool,
        hq: QuadrantHandBlocks,
        profile: PatientProfile,
        hand_blocks_upper: bool = False,
        hand_blocks_lower: bool = False,
    ) -> DentalZoneInfo:
        observed = set(
            _fdi_from_quadrants(
                grid,
                mar,
                hq,
                profile,
                lower_bright=lower_bright,
                yaw_deg=yaw_deg,
                hand_blocks_upper=hand_blocks_upper,
                hand_blocks_lower=hand_blocks_lower,
            )
        )

        if observed:
            base = DentalZoneInfo(
                zone_id="MASK_DETECT",
                label="Sector dental detectado",
                arch="MIXTA",
                side="ANTERIOR",
                fdi_active=(),
                confidence=_bright_confidence(upper_bright, lower_bright),
                yaw_deg=yaw_deg,
                mouth_open=True,
            )
            return self._apply_temporal(observed, base, grid=grid, hq=hq, mar=mar)

        if hand_blocking:
            return self._apply_temporal(
                set(),
                DentalZoneInfo(
                    zone_id="HAND_BLOCK",
                    label="Boca obstruida (mano)",
                    arch="NINGUNA",
                    side="BLOCKED",
                    fdi_active=(),
                    confidence=0.5,
                    yaw_deg=yaw_deg,
                    mouth_open=True,
                ),
                grid=grid,
                hq=hq,
                mar=mar,
            )

        return self._apply_temporal(
            set(),
            DentalZoneInfo(
                zone_id="OPEN_LOW_VIS",
                label="Boca abierta (sin dientes visibles)",
                arch="MIXTA",
                side="ANTERIOR",
                fdi_active=(),
                confidence=0.35,
                yaw_deg=yaw_deg,
                mouth_open=True,
            ),
            grid=grid,
            hq=hq,
            mar=mar,
        )

    def _apply_temporal(
        self,
        observed: Set[int],
        base: DentalZoneInfo,
        grid: Optional[Dict[str, GridCell]] = None,
        hq: Optional[QuadrantHandBlocks] = None,
        mar: float = MAR_OPEN,
    ) -> DentalZoneInfo:
        smoothed = self._tooth_buffer.update(observed)
        q_ev = _quadrant_evidence_from_grid(grid) if grid else {}
        fdi_conf = tuple(sorted(smoothed.items()))

        if not smoothed:
            return replace(
                base,
                fdi_active=(),
                quadrant_evidence=q_ev,
                fdi_confidence=(),
            )

        fdi = tuple(sorted(smoothed.keys()))
        conf = float(np.mean(list(smoothed.values())))
        blocks = hq or QuadrantHandBlocks()
        label = _label_from_fdi(fdi, blocks, mar)
        zone_id = base.zone_id
        if zone_id in ("OPEN_LOW_VIS", "HAND_BLOCK") or zone_id.startswith("PROFILE_"):
            zone_id = "MASK_DETECT" if base.arch != "PERFIL" else base.zone_id
        if base.arch == "PERFIL" and fdi:
            zone_id = base.zone_id

        return replace(
            base,
            zone_id=zone_id,
            label=label,
            fdi_active=fdi,
            confidence=conf,
            quadrant_evidence=q_ev,
            fdi_confidence=fdi_conf,
        )

    def reset(self) -> None:
        self._smooth_mar = None
        self._smooth_upper_bright = None
        self._smooth_lower_bright = None
        self._last_teeth_debug = None
        self._last_grid = None
        self._tooth_buffer.reset()


def _mouth_aspect_ratio(geometry: MouthGeometry) -> float:
    lip_h = geometry.lower_lip_y - geometry.upper_lip_y
    mouth_w = geometry.corner_right_x - geometry.corner_left_x
    return float(lip_h / max(mouth_w, 1.0))


def _estimate_yaw(geometry: MouthGeometry) -> Tuple[float, float]:
    face_cx = (geometry.cheek_left_x + geometry.cheek_right_x) * 0.5
    face_w = max(geometry.cheek_right_x - geometry.cheek_left_x, 40.0)
    yaw_norm = (geometry.nose_x - face_cx) / (face_w * 0.5)
    yaw_norm = float(np.clip(yaw_norm, -1.2, 1.2))
    return yaw_norm, yaw_norm * 35.0


def _lip_as_roi(inner_lip: InnerLipPolygon) -> MouthROI:
    x, y, bw, bh = inner_lip.bbox
    return MouthROI(
        center_x=x + bw * 0.5,
        center_y=y + bh * 0.5,
        width=bw,
        height=bh,
        x=x,
        y=y,
    )


def _quad_bright_local(
    hsv: np.ndarray,
    mouth_mask: np.ndarray,
    y1: int,
    y2: int,
    x1: int,
    x2: int,
) -> float:
    """Brillo relativo HSV calculado solo dentro del cuadrante."""
    cell_m = mouth_mask[y1:y2, x1:x2]
    cell_h = hsv[y1:y2, x1:x2]
    denom = int(np.count_nonzero(cell_m))
    if denom < 6:
        return 0.0

    valid = cell_m > 0
    s = cell_h[:, :, 1]
    v = cell_h[:, :, 2]
    v_vals = v[valid]
    if v_vals.size < 6:
        return 0.0

    v_mean = float(v_vals.mean())
    # Nueva logica: el pixel debe superar el umbral relativo Y un umbral absoluto minimo
    v_thresh = max(v_mean + HSV_DELTA_V, HSV_V_MIN_ABSOLUTE)
    teeth = (s < HSV_S_MAX) & (v > v_thresh) & valid
    
    return float(np.count_nonzero(teeth)) / float(denom)


def _teeth_mask_from_hsv(
    hsv: np.ndarray,
    mouth_mask: np.ndarray,
) -> np.ndarray:
    """Píxeles diente: S baja y V por encima de la media interna."""
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    valid = mouth_mask > 0
    if not np.any(valid):
        return np.zeros_like(mouth_mask, dtype=np.uint8)

    v_vals = v[valid]
    v_mean = float(v_vals.mean())
    v_thresh = max(v_mean + HSV_DELTA_V, HSV_V_MIN_ABSOLUTE)
    teeth = (s < HSV_S_MAX) & (v > v_thresh) & valid
    min_teeth = max(8, int(np.count_nonzero(valid)) * 0.02)
    if int(np.count_nonzero(teeth)) < min_teeth:
        v_thresh = float(np.percentile(v_vals, 72))
        teeth = (s < HSV_S_MAX) & (v > v_thresh) & valid
    return (teeth.astype(np.uint8)) * 255


def _mouth_quadrants_from_inner_lip(
    frame_bgr: np.ndarray,
    inner_lip: InnerLipPolygon,
    geometry: MouthGeometry,
) -> Tuple[Dict[str, GridCell], float, float, np.ndarray]:
    """Rejilla 2x2: sup_izq, sup_der, inf_izq, inf_der (vista espejo)."""
    x, y, bw, bh = inner_lip.bbox
    h_img, w_img = frame_bgr.shape[:2]
    x2 = min(w_img, x + bw)
    y2 = min(h_img, y + bh)
    bw = x2 - x
    bh = y2 - y
    if bw < 2 or bh < 2:
        empty = {k: GridCell(0.0) for k in QUADRANT_KEYS}
        return empty, 0.0, 0.0, np.zeros((1, 1), dtype=np.uint8)

    crop = frame_bgr[y:y2, x:x2]
    local_pts = inner_lip.points - np.array([x, y], dtype=np.int32)
    mouth_mask = np.zeros((bh, bw), dtype=np.uint8)
    cv2.fillPoly(mouth_mask, [local_pts], 255)

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    teeth_mask = _teeth_mask_from_hsv(hsv, mouth_mask)

    split = BocaTracker.mouth_quadrant_split(inner_lip, geometry, _lip_as_roi(inner_lip))
    arch_mid_y = int(np.clip(split.arch_mid_y - y, 1, bh - 1))
    mid_x = int(np.clip(split.mid_x - x, 1, bw - 1))

    grid = {
        "sup_der": GridCell(_quad_bright_local(hsv, mouth_mask, 0, arch_mid_y, 0, mid_x)),
        "sup_izq": GridCell(_quad_bright_local(hsv, mouth_mask, 0, arch_mid_y, mid_x, bw)),
        "inf_der": GridCell(_quad_bright_local(hsv, mouth_mask, arch_mid_y, bh, 0, mid_x)),
        "inf_izq": GridCell(_quad_bright_local(hsv, mouth_mask, arch_mid_y, bh, mid_x, bw)),
    }

    upper_m = mouth_mask[:arch_mid_y, :]
    lower_m = mouth_mask[arch_mid_y:, :]
    upper_t = teeth_mask[:arch_mid_y, :]
    lower_t = teeth_mask[arch_mid_y:, :]

    u_denom = max(1, int(np.count_nonzero(upper_m)))
    l_denom = max(1, int(np.count_nonzero(lower_m)))
    upper_bright = float(np.count_nonzero(upper_t)) / float(u_denom)
    lower_bright = float(np.count_nonzero(lower_t)) / float(l_denom)

    return grid, upper_bright, lower_bright, teeth_mask


def _quadrant_evidence_from_grid(grid: Dict[str, GridCell]) -> Dict[str, float]:
    return {key: grid[key].bright_frac for key in QUADRANT_KEYS}


def _fdi_from_quadrant_evidence(
    bright_frac: float,
    teeth: tuple[int, ...],
    min_ratio: float = BRIGHT_QUADRANT_MIN,
    mar: float = MAR_OPEN,
) -> list[int]:
    """Cuántos dientes mesial→distal activar según ratio HSV del cuadrante."""
    if bright_frac < min_ratio:
        return []
    if bright_frac >= BRIGHT_QUADRANT_FULL:
        return list(teeth)

    n = int(np.ceil(bright_frac / EVIDENCE_PER_TOOTH))
    n = int(np.clip(n, 1, len(teeth)))
    if mar >= MAR_WIDE_OPEN:
        n = max(n, min(MIN_TEETH_WIDE_QUADRANT, len(teeth)))
    elif mar >= MAR_OPEN:
        n = max(n, min(MIN_TEETH_OPEN_QUADRANT, len(teeth)))
    return list(teeth[:n])


def _balance_quadrant_pairs(
    per_quad: Dict[str, list[int]],
    profile: PatientProfile,
    mar: float,
) -> None:
    """
    En vista frontal, el labio/lengua oscurece un lado inferior: iguala pares
    sup_izq/sup_der e inf_izq/inf_der si ambos tienen evidencia.
    """
    if mar < MAR_OPEN:
        return

    teeth_map = {
        "sup_izq": profile.quad_sup_izq,
        "sup_der": profile.quad_sup_der,
        "inf_izq": profile.quad_inf_izq,
        "inf_der": profile.quad_inf_der,
    }
    for left, right in (("sup_izq", "sup_der"), ("inf_izq", "inf_der")):
        l_list = per_quad.get(left, [])
        r_list = per_quad.get(right, [])
        if not l_list or not r_list:
            continue
        target = max(len(l_list), len(r_list))
        per_quad[left] = list(teeth_map[left][:target])
        per_quad[right] = list(teeth_map[right][:target])


def _profile_observed_fdi(
    yaw_deg: float,
    upper_bright: float,
    lower_bright: float,
    hq: QuadrantHandBlocks,
) -> Set[int]:
    observed: list[int] = []
    if yaw_deg < 0:
        if upper_bright >= BRIGHT_ARCH_MEAN_MIN and not hq.sup_der:
            observed.extend(
                _fdi_from_quadrant_evidence(
                    upper_bright, POST_DER_SUP, mar=MAR_WIDE_OPEN,
                )
            )
        if lower_bright >= BRIGHT_ARCH_MEAN_MIN and not hq.inf_der:
            observed.extend(
                _fdi_from_quadrant_evidence(
                    lower_bright, POST_DER_INF, mar=MAR_WIDE_OPEN,
                )
            )
    else:
        if upper_bright >= BRIGHT_ARCH_MEAN_MIN and not hq.sup_izq:
            observed.extend(
                _fdi_from_quadrant_evidence(
                    upper_bright, POST_IZQ_SUP, mar=MAR_WIDE_OPEN,
                )
            )
        if lower_bright >= BRIGHT_ARCH_MEAN_MIN and not hq.inf_izq:
            observed.extend(
                _fdi_from_quadrant_evidence(
                    lower_bright, POST_IZQ_INF, mar=MAR_WIDE_OPEN,
                )
            )
    return set(observed)


def _fdi_from_quadrants(
    grid: Dict[str, GridCell],
    mar: float,
    hq: QuadrantHandBlocks,
    profile: PatientProfile,
    lower_bright: float = 0.0,
    yaw_deg: float = 0.0,
    hand_blocks_upper: bool = False,
    hand_blocks_lower: bool = False,
) -> list[int]:
    if mar < MAR_OPEN:
        return []

    per_quad: Dict[str, list[int]] = {k: [] for k in QUADRANT_KEYS}
    mapping = (
        ("sup_izq", profile.quad_sup_izq, hq.sup_izq),
        ("sup_der", profile.quad_sup_der, hq.sup_der),
        ("inf_izq", profile.quad_inf_izq, hq.inf_izq),
        ("inf_der", profile.quad_inf_der, hq.inf_der),
    )
    for key, teeth, blocked in mapping:
        if blocked:
            continue
        if hand_blocks_upper and key.startswith("sup_"):
            continue
        if hand_blocks_lower and key.startswith("inf_"):
            continue
        if yaw_deg > PROFILE_YAW_DEG and key in ("sup_der", "inf_der"):
            continue
        if yaw_deg < -PROFILE_YAW_DEG and key in ("sup_izq", "inf_izq"):
            continue
        cell_frac = grid[key].bright_frac
        if key.startswith("inf_"):
            if lower_bright < BRIGHT_ARCH_MEAN_MIN and cell_frac < BRIGHT_QUADRANT_MIN:
                continue
        per_quad[key] = _fdi_from_quadrant_evidence(
            cell_frac, teeth, mar=mar,
        )

    _balance_quadrant_pairs(per_quad, profile, mar)

    fdi: list[int] = []
    for key in QUADRANT_KEYS:
        fdi.extend(per_quad[key])
    return fdi


def apply_temporal_to_zone(
    buffer: TemporalToothBuffer,
    zone: DentalZoneInfo,
    observed: Optional[Set[int]] = None,
    grid: Optional[Dict[str, GridCell]] = None,
    hq: Optional[QuadrantHandBlocks] = None,
    mar: float = MAR_OPEN,
) -> DentalZoneInfo:
    """Suaviza FDI crudos (p. ej. salida YOLO) con el buffer compartido."""
    obs = observed if observed is not None else set(zone.fdi_active)
    smoothed = buffer.update(obs)
    q_ev = _quadrant_evidence_from_grid(grid) if grid else dict(zone.quadrant_evidence)
    fdi_conf = tuple(sorted(smoothed.items()))

    if not smoothed:
        return replace(
            zone,
            fdi_active=(),
            quadrant_evidence=q_ev,
            fdi_confidence=(),
        )

    fdi = tuple(sorted(smoothed.keys()))
    conf = float(np.mean(list(smoothed.values())))
    blocks = hq or QuadrantHandBlocks()
    label = _label_from_fdi(fdi, blocks, mar)
    return replace(
        zone,
        label=label,
        fdi_active=fdi,
        confidence=conf,
        quadrant_evidence=q_ev,
        fdi_confidence=fdi_conf,
    )


def _label_from_fdi(
    fdi: tuple[int, ...],
    hq: QuadrantHandBlocks,
    mar: float,
) -> str:
    active = set(fdi)

    def quad_on(teeth: tuple[int, ...], blocked: bool) -> bool:
        return bool(active & set(teeth)) and not blocked

    n_q = sum(
        (
            quad_on(QUAD_SUP_IZQ, hq.sup_izq),
            quad_on(QUAD_SUP_DER, hq.sup_der),
            quad_on(QUAD_INF_IZQ, hq.inf_izq),
            quad_on(QUAD_INF_DER, hq.inf_der),
        )
    )
    blocked_n = sum((hq.sup_izq, hq.sup_der, hq.inf_izq, hq.inf_der))

    if blocked_n and n_q == 0:
        return "Boca obstruida (mano)"
    if n_q == 4:
        return "4 cuadrantes visibles"
    if n_q == 3:
        return "3 cuadrantes visibles"
    if n_q == 2:
        return "2 cuadrantes visibles"
    if n_q == 1:
        parts = []
        if active & set(QUAD_SUP_IZQ) and not hq.sup_izq:
            parts.append("sup. izq.")
        if active & set(QUAD_SUP_DER) and not hq.sup_der:
            parts.append("sup. der.")
        if active & set(QUAD_INF_IZQ) and not hq.inf_izq:
            parts.append("inf. izq.")
        if active & set(QUAD_INF_DER) and not hq.inf_der:
            parts.append("inf. der.")
        return "Cuadrante: " + ", ".join(parts)
    if mar >= MAR_WIDE_OPEN:
        return "Boca abierta en primer plano"
    return "Sector dental detectado"


def _bright_confidence(upper_bright: float, lower_bright: float) -> float:
    return float(np.clip(0.45 + max(upper_bright, lower_bright) * 1.5, 0.0, 1.0))


def zone_from_yolo_fdi(
    fdi_active: tuple[int, ...],
    profile: PatientProfile,
    hand_quadrants: QuadrantHandBlocks,
    hand_blocking: bool = False,
    yaw_deg: float = 0.0,
    n_detections: int = 0,
) -> DentalZoneInfo:
    """Construye DentalZoneInfo a partir de detecciones YOLO (FDI ya resueltos)."""
    valid = set(profile.upper_fdi) | set(profile.lower_fdi)
    blocked = hand_quadrants

    fdi = tuple(
        sorted(t for t in fdi_active if t in valid and _fdi_not_blocked(t, blocked, profile))
    )

    if hand_blocking and not fdi:
        return DentalZoneInfo(
            zone_id="HAND_BLOCK",
            label="Boca obstruida (mano)",
            arch="NINGUNA",
            side="BLOCKED",
            fdi_active=(),
            confidence=0.6,
            yaw_deg=yaw_deg,
            mouth_open=True,
        )

    if not fdi:
        return DentalZoneInfo(
            zone_id="YOLO_NONE",
            label="YOLO: sin dientes en boca",
            arch="NINGUNA",
            side="ANTERIOR",
            fdi_active=(),
            confidence=0.4,
            yaw_deg=yaw_deg,
            mouth_open=True,
        )

    conf = float(np.clip(0.5 + 0.05 * min(n_detections, 10), 0.0, 1.0))
    return DentalZoneInfo(
        zone_id="YOLO_DETECT",
        label=_label_from_fdi(fdi, blocked, MAR_WIDE_OPEN),
        arch="MIXTA",
        side="ANTERIOR",
        fdi_active=fdi,
        confidence=conf,
        yaw_deg=yaw_deg,
        mouth_open=True,
    )


def _fdi_not_blocked(
    tooth: int,
    hq: QuadrantHandBlocks,
    profile: PatientProfile,
) -> bool:
    if tooth in profile.quad_sup_izq and hq.sup_izq:
        return False
    if tooth in profile.quad_sup_der and hq.sup_der:
        return False
    if tooth in profile.quad_inf_izq and hq.inf_izq:
        return False
    if tooth in profile.quad_inf_der and hq.inf_der:
        return False
    return True


def dental_quadrant_telemetry(
    zone: Optional[DentalZoneInfo],
    hq: QuadrantHandBlocks,
    profile: PatientProfile,
) -> tuple[bool, bool, bool, bool]:
    """
    Estado por cuadrante para WebSocket (vista espejo / paciente).

    upper_left, upper_right, lower_left, lower_right — True si hay FDI activo
  y el cuadrante no está bloqueado por mano.
    """
    active = set(zone.fdi_active) if zone and zone.fdi_active else set()

    def on(teeth: tuple[int, ...], blocked: bool) -> bool:
        return bool(active & set(teeth)) and not blocked

    return (
        on(profile.quad_sup_izq, hq.sup_izq),
        on(profile.quad_sup_der, hq.sup_der),
        on(profile.quad_inf_izq, hq.inf_izq),
        on(profile.quad_inf_der, hq.inf_der),
    )


def _unknown_zone() -> DentalZoneInfo:
    return DentalZoneInfo(
        zone_id="UNKNOWN",
        label="Zona no determinada",
        arch="-",
        side="-",
        fdi_active=(),
        confidence=0.0,
        mouth_open=False,
    )


def draw_zone_banner(
    frame: np.ndarray,
    zone: Optional[DentalZoneInfo],
    text_y: int = 124,
) -> None:
    if zone is None or zone.zone_id == "UNKNOWN":
        text, color = "DIENTES: ---", (140, 140, 140)
    elif zone.zone_id in ("CLOSED", "OPEN_LOW_VIS", "HAND_BLOCK") or (
        not zone.fdi_active and zone.zone_id in ("OPEN_LOW_VIS", "HAND_BLOCK")
    ):
        text = f"DIENTES: {zone.label}"
        color = (140, 140, 140)
    else:
        text = f"DIENTES: {zone.label}"
        if zone.arch == "PERFIL":
            text += f"  |  Yaw {zone.yaw_deg:+.0f}"
        if zone.fdi_active and zone.confidence < 0.99:
            text += f"  |  conf {int(zone.confidence * 100)}%"
        color = HIGHLIGHT_BGR

    max_chars = 52
    if len(text) > max_chars:
        text = text[: max_chars - 3] + "..."

    cv2.putText(
        frame, text, (16, text_y), cv2.FONT_HERSHEY_DUPLEX, 0.45, color, 1, cv2.LINE_AA,
    )


def draw_right_sidebar(
    frame: np.ndarray,
    zone: Optional[DentalZoneInfo],
    profile: PatientProfile,
    patient_index: int,
    session_sec: float,
    video_width: int,
) -> None:
    """Panel derecho: selector de perfil + odontograma FDI."""
    h, w = frame.shape[:2]
    x0 = video_width
    sidebar_w = w - video_width
    if sidebar_w < 80:
        return

    cv2.rectangle(frame, (x0, 0), (w - 1, h - 1), (28, 28, 32), -1)
    cv2.line(frame, (x0, 0), (x0, h - 1), (90, 90, 90), 1, cv2.LINE_AA)

    cv2.putText(
        frame, "PACIENTE", (x0 + 12, 28),
        cv2.FONT_HERSHEY_DUPLEX, 0.5, (220, 220, 220), 1, cv2.LINE_AA,
    )
    modes = ("NINO", "ADULTO", "ABUELO")
    for i, name in enumerate(modes):
        y = 52 + i * 28
        selected = i == patient_index
        bg = (55, 95, 140) if selected else (45, 45, 50)
        cv2.rectangle(frame, (x0 + 10, y - 16), (x0 + sidebar_w - 10, y + 8), bg, -1)
        if selected:
            cv2.rectangle(
                frame, (x0 + 10, y - 16), (x0 + sidebar_w - 10, y + 8),
                HIGHLIGHT_BGR, 2, cv2.LINE_AA,
            )
        cv2.putText(
            frame, name, (x0 + 20, y),
            cv2.FONT_HERSHEY_DUPLEX, 0.45,
            (255, 255, 255) if selected else (160, 160, 160),
            1, cv2.LINE_AA,
        )

    cv2.putText(
        frame, profile.label, (x0 + 12, 148),
        cv2.FONT_HERSHEY_SIMPLEX, 0.38, CYAN_BGR, 1, cv2.LINE_AA,
    )

    panel_top = 168
    panel_w = sidebar_w - 16
    panel_h = min(200, h - panel_top - 70)
    odon_x = x0 + 8
    odon_y = panel_top

    overlay = frame.copy()
    cv2.rectangle(
        overlay, (odon_x, odon_y), (odon_x + panel_w, odon_y + panel_h), PANEL_BG, -1,
    )
    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
    cv2.rectangle(
        frame, (odon_x, odon_y), (odon_x + panel_w, odon_y + panel_h), (90, 90, 90), 1,
    )

    cv2.putText(
        frame, "ODONTOGRAMA", (odon_x + 8, odon_y + 18),
        cv2.FONT_HERSHEY_DUPLEX, 0.4, (220, 220, 220), 1, cv2.LINE_AA,
    )

    active = set(zone.fdi_active) if zone and zone.fdi_active else set()
    valid = set(profile.upper_fdi) | set(profile.lower_fdi)
    active &= valid

    def draw_arch_row(fdi_row: tuple[int, ...], row_y: int) -> None:
        n = max(len(fdi_row), 1)
        cell_w = max(8, (panel_w - 20) // n)
        font = 0.24 if n > 12 else 0.28
        rad = 5 if n > 12 else 6
        for i, tooth in enumerate(fdi_row):
            cx = odon_x + 10 + i * cell_w + cell_w // 2
            cy = row_y
            is_on = tooth in active
            color = HIGHLIGHT_BGR if is_on else TOOTH_IDLE_BGR
            cv2.circle(frame, (cx, cy), rad, color, -1, cv2.LINE_AA)
            cv2.putText(
                frame, str(tooth), (cx - 12, cy + 18),
                cv2.FONT_HERSHEY_SIMPLEX, font,
                HIGHLIGHT_BGR if is_on else TOOTH_TEXT_BGR, 1, cv2.LINE_AA,
            )

    draw_arch_row(profile.upper_fdi, odon_y + 42)
    draw_arch_row(profile.lower_fdi, odon_y + 42 + panel_h // 2)

    n_act = len(active)
    status = f"{n_act}/{profile.tooth_count} activos"
    if zone and zone.zone_id != "UNKNOWN" and zone.fdi_active:
        status += f"  {int(zone.confidence * 100)}%"
    cv2.putText(
        frame, status, (odon_x + 8, odon_y + panel_h - 6),
        cv2.FONT_HERSHEY_SIMPLEX, 0.34, (255, 255, 0), 1, cv2.LINE_AA,
    )

    cv2.putText(
        frame, f"Sesion: {session_sec:.0f}s", (x0 + 12, h - 52),
        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 220, 255), 1, cv2.LINE_AA,
    )
    cv2.putText(
        frame, "S = captura  Q = salir", (x0 + 12, h - 28),
        cv2.FONT_HERSHEY_SIMPLEX, 0.34, (140, 140, 140), 1, cv2.LINE_AA,
    )


def draw_odontogram_panel(
    frame: np.ndarray,
    zone: Optional[DentalZoneInfo],
    profile: Optional[PatientProfile] = None,
    patient_index: int = 1,
    session_sec: float = 0.0,
    video_width: int = 0,
) -> None:
    """Compatibilidad: dibuja en barra inferior si no hay sidebar."""
    prof = profile or PROFILE_ADULTO
    if video_width > 0 and frame.shape[1] > video_width + 100:
        draw_right_sidebar(frame, zone, prof, patient_index, session_sec, video_width)
        return

    h, w = frame.shape[:2]
    panel_w, panel_h = 300, 118
    x0 = w - panel_w - 12
    y0 = h - panel_h - 12
    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + panel_w, y0 + panel_h), PANEL_BG, -1)
    cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)
    active = set(zone.fdi_active) if zone and zone.fdi_active else set()
    n = len(prof.upper_fdi)
    cell_w = (panel_w - 24) // max(n, 1)
    for row_i, fdi_row in enumerate((prof.upper_fdi, prof.lower_fdi)):
        row_y = y0 + 38 + row_i * 40
        for i, tooth in enumerate(fdi_row):
            cx = x0 + 12 + i * cell_w + cell_w // 2
            is_on = tooth in active
            cv2.circle(
                frame, (cx, row_y), 6,
                HIGHLIGHT_BGR if is_on else TOOTH_IDLE_BGR, -1, cv2.LINE_AA,
            )
