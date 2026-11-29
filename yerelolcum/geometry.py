"""Silüet (maske) üzerinde geometrik ölçüm fonksiyonları.

Tüm fonksiyonlar ikili maske (H x W, bool) ve piksel koordinatlarıyla çalışır.
Görüntü koordinatları: x sağa, y aşağı doğru artar.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class Extent:
    """Kişinin maskedeki dikey sınırları (piksel)."""

    top: int     # başın en üst noktası
    bottom: int  # tabanın en alt noktası

    @property
    def height_px(self) -> int:
        return self.bottom - self.top + 1

    def y_at_fraction(self, frac_from_floor: float) -> float:
        """Yerden boy oranı (0 = taban, 1 = baş tepesi) için y koordinatı."""
        return self.bottom - frac_from_floor * (self.height_px - 1)

    def fraction_at_y(self, y: float) -> float:
        return (self.bottom - y) / (self.height_px - 1)


def person_extent(mask: np.ndarray) -> Extent:
    rows = np.flatnonzero(mask.any(axis=1))
    if rows.size == 0:
        raise ValueError("Maske boş: kişi bulunamadı.")
    return Extent(int(rows[0]), int(rows[-1]))


def run_containing(row: np.ndarray, x: float) -> tuple[int, int] | None:
    """Satırda x'i içeren kesintisiz maske dizisinin [başlangıç, bitiş] indeksleri.

    x maske dışındaysa en yakın diziyi döndürür. Satır boşsa None.
    """
    idx = np.flatnonzero(row)
    if idx.size == 0:
        return None
    # kesintisiz dizilere böl
    breaks = np.flatnonzero(np.diff(idx) > 1)
    starts = np.concatenate(([idx[0]], idx[breaks + 1]))
    ends = np.concatenate((idx[breaks], [idx[-1]]))
    xi = int(round(x))
    for s, e in zip(starts, ends):
        if s <= xi <= e:
            return int(s), int(e)
    # en yakın dizi
    dist = np.minimum(np.abs(starts - xi), np.abs(ends - xi))
    k = int(np.argmin(dist))
    return int(starts[k]), int(ends[k])


def horizontal_width(mask: np.ndarray, y: float, x_center: float) -> float | None:
    """y satırında x_center'ı içeren dizinin genişliği (piksel)."""
    yi = int(round(y))
    if not 0 <= yi < mask.shape[0]:
        return None
    r = run_containing(mask[yi], x_center)
    if r is None:
        return None
    return float(r[1] - r[0] + 1)


def horizontal_run(mask: np.ndarray, y: float, x_center: float) -> tuple[int, int] | None:
    yi = int(round(y))
    if not 0 <= yi < mask.shape[0]:
        return None
    return run_containing(mask[yi], x_center)


def full_row_width(mask: np.ndarray, y: float) -> float | None:
    """Satırdaki en soldan en sağa maske genişliği (yan görünüm derinliği için)."""
    yi = int(round(y))
    if not 0 <= yi < mask.shape[0]:
        return None
    idx = np.flatnonzero(mask[yi])
    if idx.size == 0:
        return None
    return float(idx[-1] - idx[0] + 1)


def width_perpendicular(
    mask: np.ndarray, center: tuple[float, float], axis_dir: tuple[float, float], max_len: float
) -> float | None:
    """Bir uzvun ekseninde, eksene dik doğrultudaki maske genişliği (piksel).

    center: eksen üzerindeki nokta (x, y); axis_dir: uzuv yönü.
    Merkezden iki yöne maske bitene kadar ilerler.
    """
    ax, ay = axis_dir
    n = math.hypot(ax, ay)
    if n == 0:
        return None
    px, py = -ay / n, ax / n  # dik birim vektör
    h, w = mask.shape
    cx, cy = center

    def walk(sign: int) -> float:
        step = 0.5
        t = 0.0
        while t < max_len:
            x = cx + sign * t * px
            y = cy + sign * t * py
            xi, yi = int(round(x)), int(round(y))
            if not (0 <= xi < w and 0 <= yi < h) or not mask[yi, xi]:
                return t
            t += step
        return t

    ci, ri = int(round(cx)), int(round(cy))
    if not (0 <= ci < w and 0 <= ri < h) or not mask[ri, ci]:
        return None
    return walk(+1) + walk(-1)


def ellipse_circumference(width: float, depth: float) -> float:
    """Ramanujan (II) yaklaşımıyla elips çevresi. width/depth = tam eksen uzunlukları."""
    a, b = width / 2.0, depth / 2.0
    if a + b == 0:
        return 0.0
    h = ((a - b) / (a + b)) ** 2
    return math.pi * (a + b) * (1 + 3 * h / (10 + math.sqrt(4 - 3 * h)))
