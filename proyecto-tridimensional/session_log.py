"""
BOA — Registro de sesión clínica (inspirado en flujos de software dental open source).

Guarda CSV con zonas activas y capturas PNG con tecla S.
"""

from __future__ import annotations

import csv
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence

import cv2
import numpy as np

SESSION_DIR = Path(__file__).resolve().parent / "sesiones_boa"

CONFIDENCE_LOG_DELTA = 0.05


class SessionRecorder:
    """Cronómetro de exposición y bitácora de dientes activos."""

    def __init__(self) -> None:
        SESSION_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._session_dir = SESSION_DIR / stamp
        self._session_dir.mkdir(parents=True, exist_ok=True)
        self._csv_path = self._session_dir / "registro.csv"
        self._start = time.perf_counter()
        self._last_active: tuple[int, ...] = ()
        self._last_confidence: Optional[float] = None
        self._shot_count = 0
        self._write_header()

    def _write_header(self) -> None:
        with self._csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "t_seg",
                    "perfil",
                    "zona",
                    "dientes_activos",
                    "cantidad",
                    "confianza",
                    "ev_sup_izq",
                    "ev_sup_der",
                    "ev_inf_izq",
                    "ev_inf_der",
                ]
            )

    @property
    def session_path(self) -> Path:
        return self._session_dir

    def elapsed_sec(self) -> float:
        return time.perf_counter() - self._start

    def update_zone(
        self,
        profile_label: str,
        zone_label: str,
        fdi_active: Sequence[int],
        confidence: float,
        quadrant_evidence: Optional[Mapping[str, float]] = None,
    ) -> None:
        active = tuple(sorted(fdi_active))
        conf_changed = (
            self._last_confidence is None
            or abs(confidence - self._last_confidence) >= CONFIDENCE_LOG_DELTA
        )
        if active == self._last_active and not conf_changed:
            return

        self._last_active = active
        self._last_confidence = confidence
        ev = quadrant_evidence or {}
        with self._csv_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    f"{self.elapsed_sec():.1f}",
                    profile_label,
                    zone_label,
                    " ".join(str(t) for t in active),
                    len(active),
                    f"{confidence:.2f}",
                    f"{ev.get('sup_izq', 0.0):.4f}",
                    f"{ev.get('sup_der', 0.0):.4f}",
                    f"{ev.get('inf_izq', 0.0):.4f}",
                    f"{ev.get('inf_der', 0.0):.4f}",
                ]
            )

    def save_snapshot(
        self,
        frame: np.ndarray,
        profile_label: str,
        zone_label: str,
    ) -> Path:
        self._shot_count += 1
        name = f"captura_{self._shot_count:03d}_{profile_label}.png"
        path = self._session_dir / name
        cv2.imwrite(str(path), frame)
        with self._csv_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    f"{self.elapsed_sec():.1f}",
                    profile_label,
                    f"SNAPSHOT:{zone_label}",
                    name,
                    0,
                    "",
                    "",
                    "",
                    "",
                    "",
                ]
            )
        return path
