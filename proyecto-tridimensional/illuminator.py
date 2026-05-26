"""
BOA — Boca Optical Assistant | Capa 3: Iluminación dental simulada.

Máscara radial gaussiana vectorizada (NumPy) con mezcla ponderada para
simular un foco de lámpara clínica sin bordes duros.
"""

from __future__ import annotations

from typing import Mapping, Optional, Tuple

import numpy as np


class DentalLight:
    """
    Simula un foco dental con máscara gaussiana y parámetros en tiempo real.

    Máscara:
        G(x,y) = exp(-d² / (2σ²)),  d² = (x-cx)² + (y-(cy+v_offset))²
        σ = radius / 3
        G' = G^γ,  γ = 0.5 + smoothness/25  (feathering)

    Mezcla ponderada:
        I_enh = clip(I · (1 + gain · G'), 0, 255)
        I_out = I·(1-G') + I_enh·G'
    """

    def apply_lighting(
        self,
        frame_bgr: np.ndarray,
        center: Optional[Tuple[float, float]],
        params: Mapping[str, float],
    ) -> np.ndarray:
        """
        Aplica iluminación simulada centrada en la boca.

        Args:
            frame_bgr: Imagen BGR uint8 (H, W, 3).
            center: (center_x, center_y) de la boca; None = sin efecto.
            params: brightness (0-100), radius (50-300), smoothness (0-100),
                v_offset (-100 a 100 píxeles).

        Returns:
            Frame BGR uint8 iluminado o copia sin cambios.
        """
        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("El frame no puede ser None ni estar vacío.")
        if center is None:
            return frame_bgr.copy()

        brightness = float(params.get("brightness", 50))
        radius = max(50.0, float(params.get("radius", 150)))
        smoothness = float(params.get("smoothness", 30))
        v_offset = float(params.get("v_offset", 0))

        # Iluminación tenue: ganancia moderada para no "quemar" la imagen.
        gain = 0.2 + (brightness / 100.0) * 1.35
        sigma = max(radius / 2.8, 1.0)
        gamma = max(0.4, 0.55 + smoothness / 30.0)

        cx, cy = center
        cy_light = cy + v_offset

        height, width = frame_bgr.shape[:2]
        mask = self._gaussian_mask(height, width, cx, cy_light, sigma, gamma)
        mask = np.clip(mask * 1.05, 0.0, 1.0)

        frame_f = frame_bgr.astype(np.float32)
        mask_3 = mask[..., np.newaxis]
        additive = 16.0 * gain * mask_3
        enhanced = np.clip(
            frame_f * (1.0 + gain * mask_3) + additive,
            0.0,
            255.0,
        )
        blend_weight = np.clip(mask_3 * (0.38 + brightness / 320.0), 0.0, 0.62)
        blended = frame_f * (1.0 - blend_weight) + enhanced * blend_weight

        return np.clip(blended, 0.0, 255.0).astype(np.uint8)

    @staticmethod
    def _gaussian_mask(
        height: int,
        width: int,
        cx: float,
        cy: float,
        sigma: float,
        gamma: float,
    ) -> np.ndarray:
        """
        Genera máscara gaussiana 2D normalizada en [0, 1] (vectorizado).

        Usa meshgrid para evaluar la distancia euclídea al centro de luz
        en todos los píxeles sin bucles Python.
        """
        yy, xx = np.meshgrid(
            np.arange(height, dtype=np.float32),
            np.arange(width, dtype=np.float32),
            indexing="ij",
        )
        dx = xx - cx
        dy = yy - cy
        dist2 = dx * dx + dy * dy
        mask = np.exp(-dist2 / (2.0 * sigma * sigma))
        return np.power(mask, gamma, dtype=np.float32)
