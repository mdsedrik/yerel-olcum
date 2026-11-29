"""Antropometrik indeksler ve vücut yağı tahmin denklemleri.

Kaynaklar:
- RFM (relative fat mass): Woolcott OO, Bergman RN. Sci Rep 2018;8:10980.
  doi:10.1038/s41598-018-29362-1
- US Navy denklemi (metrik): Hodgdon JA, Beckett MB. Naval Health Research
  Center Report No. 84-11, 1984.

Bu denklemler mezura ile alınmış ölçümler için geliştirilmiştir; fotoğraftan
türetilen ölçümlerle kullanımı valide edilmemiştir. Çıktılar "tahmin"dir.
"""
from __future__ import annotations

import math


def bmi(weight_kg: float, height_cm: float) -> float:
    m = height_cm / 100.0
    return weight_kg / (m * m)


def waist_hip_ratio(waist_cm: float, hip_cm: float) -> float:
    return waist_cm / hip_cm


def waist_height_ratio(waist_cm: float, height_cm: float) -> float:
    return waist_cm / height_cm


def rfm(height_cm: float, waist_cm: float, sex: str) -> float:
    """Relative fat mass (% vücut yağı tahmini). sex: 'E' veya 'K'."""
    base = 64.0 - 20.0 * (height_cm / waist_cm)
    return base + (12.0 if sex == "K" else 0.0)


def navy_body_fat(height_cm: float, neck_cm: float, waist_cm: float, hip_cm: float | None, sex: str) -> float | None:
    """US Navy çevre denklemi (% vücut yağı tahmini), metrik form."""
    if sex == "E":
        d = waist_cm - neck_cm
        if d <= 0:
            return None
        return 495.0 / (1.0324 - 0.19077 * math.log10(d) + 0.15456 * math.log10(height_cm)) - 450.0
    if hip_cm is None:
        return None
    d = waist_cm + hip_cm - neck_cm
    if d <= 0:
        return None
    return 495.0 / (1.29579 - 0.35004 * math.log10(d) + 0.22100 * math.log10(height_cm)) - 450.0
