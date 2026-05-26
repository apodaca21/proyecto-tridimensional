"""
BOA — Suavizado temporal de activación FDI por diente.
"""

from __future__ import annotations

from collections import deque
from typing import Dict, Set


class TemporalToothBuffer:
    """Voto mayoritario por diente FDI en una ventana deslizante de frames."""

    def __init__(self, window: int = 7, activation_ratio: float = 0.55) -> None:
        self.window = window
        self.activation_ratio = activation_ratio
        self._history: Dict[int, deque[bool]] = {}

    def reset(self) -> None:
        self._history.clear()

    def update(self, observed_fdi_ids: Set[int]) -> Dict[int, float]:
        """Devuelve FDI activos con confianza temporal (hits / window)."""
        for fdi in observed_fdi_ids:
            if fdi not in self._history:
                self._history[fdi] = deque(maxlen=self.window)

        for fdi, buf in self._history.items():
            buf.append(fdi in observed_fdi_ids)

        min_hits = max(1, int(self.window * self.activation_ratio))
        result: Dict[int, float] = {}
        for fdi, buf in self._history.items():
            hits = sum(buf)
            if hits >= min_hits:
                result[fdi] = hits / self.window
        return result
