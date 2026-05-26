"""
BOA — Perfiles de dentición (FDI) por etapa de vida.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

# Adulto permanente (32)
UPPER_ADULT = (18, 17, 16, 15, 14, 13, 12, 11, 21, 22, 23, 24, 25, 26, 27, 28)
LOWER_ADULT = (48, 47, 46, 45, 44, 43, 42, 41, 31, 32, 33, 34, 35, 36, 37, 38)

# Niño deciduo (20)
UPPER_CHILD = (55, 54, 53, 52, 51, 61, 62, 63, 64, 65)
LOWER_CHILD = (85, 84, 83, 82, 81, 71, 72, 73, 74, 75)

# Abuelo: permanente sin terceros molares (28)
UPPER_ELDER = (17, 16, 15, 14, 13, 12, 11, 21, 22, 23, 24, 25, 26, 27)
LOWER_ELDER = (47, 46, 45, 44, 43, 42, 41, 31, 32, 33, 34, 35, 36, 37)


@dataclass(frozen=True)
class PatientProfile:
    profile_id: str
    label: str
    upper_fdi: tuple[int, ...]
    lower_fdi: tuple[int, ...]
    quad_sup_izq: tuple[int, ...]
    quad_sup_der: tuple[int, ...]
    quad_inf_izq: tuple[int, ...]
    quad_inf_der: tuple[int, ...]

    @property
    def tooth_count(self) -> int:
        return len(self.upper_fdi) + len(self.lower_fdi)


PROFILE_NINO = PatientProfile(
    profile_id="NINO",
    label="Nino (20 dientes)",
    upper_fdi=UPPER_CHILD,
    lower_fdi=LOWER_CHILD,
    quad_sup_izq=(61, 62, 63, 64, 65),
    quad_sup_der=(51, 52, 53, 54, 55),
    quad_inf_izq=(71, 72, 73, 74, 75),
    quad_inf_der=(81, 82, 83, 84, 85),
)

PROFILE_ADULTO = PatientProfile(
    profile_id="ADULTO",
    label="Adulto (32 dientes)",
    upper_fdi=UPPER_ADULT,
    lower_fdi=LOWER_ADULT,
    quad_sup_izq=(21, 22, 23, 24, 25, 26, 27, 28),
    quad_sup_der=(11, 12, 13, 14, 15, 16, 17, 18),
    quad_inf_izq=(31, 32, 33, 34, 35, 36, 37, 38),
    quad_inf_der=(41, 42, 43, 44, 45, 46, 47, 48),
)

PROFILE_ABUELO = PatientProfile(
    profile_id="ABUELO",
    label="Abuelo (28 dientes)",
    upper_fdi=UPPER_ELDER,
    lower_fdi=LOWER_ELDER,
    quad_sup_izq=(21, 22, 23, 24, 25, 26, 27),
    quad_sup_der=(11, 12, 13, 14, 15, 16, 17),
    quad_inf_izq=(31, 32, 33, 34, 35, 36, 37),
    quad_inf_der=(41, 42, 43, 44, 45, 46, 47),
)

PROFILES: tuple[PatientProfile, ...] = (PROFILE_NINO, PROFILE_ADULTO, PROFILE_ABUELO)


def profile_from_index(index: int) -> PatientProfile:
    idx = int(max(0, min(index, len(PROFILES) - 1)))
    return PROFILES[idx]
