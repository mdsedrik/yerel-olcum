"""Ön + yan silüetten çevre ölçümleri.

Yöntem: Her ölçüm seviyesinde ön görüntüden genişlik (koronal), yan görüntüden
derinlik (sagital) alınır; kesit elips varsayılarak çevre hesaplanır. Üst kol
için yan görünümde kol gövdeyle örtüştüğünden dairesel kesit varsayılır.
Piksel → cm ölçeği, girilen boydan (baş tepesi–taban) hesaplanır.

Seviye tanımları yaklaşık anatomik karşılıklardır; validasyonla
düzeltilmeleri için tüm oranlar LEVELS içinde toplanmıştır.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import formulas
from .geometry import (
    Extent,
    ellipse_circumference,
    horizontal_run,
    person_extent,
    width_perpendicular,
)
from .pose import (
    ANKLE_L, ANKLE_R, ELBOW_L, ELBOW_R, HIP_L, HIP_R, KNEE_L, KNEE_R,
    MOUTH_L, MOUTH_R, SHOULDER_L, SHOULDER_R, WRIST_L, WRIST_R, PoseResult,
)

LEVELS = {
    # boyun: omuz hattından ağız hizasına doğru, en dar noktanın arandığı aralık
    "neck_search": (0.15, 0.85),
    # kalça ekleminden omuz hattına doğru oran (bel: alt kosta–iliak krest ortası yaklaşımı)
    "waist_from_hip": 0.30,
    # kalça için en geniş noktanın aranacağı aralık (gövde boyu oranı, + aşağı)
    "hip_search": (-0.05, 0.25),
    # uyluk: kalça→diz ekseninde konum
    "thigh_t": 0.5,
    # baldır: diz→ayak bileği ekseninde en geniş noktanın arandığı aralık
    "calf_search": (0.15, 0.45),
    # üst kol: omuz→dirsek ekseninde konum
    "arm_t": 0.5,
}

KEY_POINTS = [SHOULDER_L, SHOULDER_R, HIP_L, HIP_R, KNEE_L, KNEE_R, ANKLE_L, ANKLE_R, ELBOW_L, ELBOW_R]

SITES = ["boyun", "bel", "kalca", "ust_kol_sag", "ust_kol_sol", "uyluk_sag", "uyluk_sol", "baldir_sag", "baldir_sol"]


@dataclass
class Issue:
    level: str   # "hata" ya da "uyari"
    message: str


@dataclass
class Measurement:
    site: str
    circumference_cm: float
    width_cm: float
    depth_cm: float | None
    front_y: float
    side_y: float | None
    note: str = ""
    front_x: float | None = None  # uzuvlar için ölçüm noktası (kontrol görseli)


@dataclass
class Result:
    measurements: dict[str, Measurement] = field(default_factory=dict)
    issues: list[Issue] = field(default_factory=list)
    scale_front: float = 0.0   # cm / piksel
    scale_side: float = 0.0

    @property
    def ok(self) -> bool:
        return not any(i.level == "hata" for i in self.issues)


# ----------------------------------------------------------------- kalite kontrol

def quality_checks(front: PoseResult | None, side: PoseResult | None) -> list[Issue]:
    issues: list[Issue] = []
    for name, v in (("Ön", front), ("Yan", side)):
        if v is None:
            issues.append(Issue("hata", f"{name} fotoğrafta kişi bulunamadı."))
            continue
        if v.n_people > 1:
            issues.append(Issue("hata", f"{name} fotoğrafta birden fazla kişi var."))
        rows = np.flatnonzero(v.mask.any(axis=1))
        if rows.size and (rows[0] <= 1 or rows[-1] >= v.mask.shape[0] - 2):
            issues.append(Issue("hata", f"{name} fotoğrafta baş veya ayaklar kadraj dışında."))
        if rows.size and rows[-1] - rows[0] < 500:
            issues.append(Issue("uyari", f"{name} fotoğrafta kişi küçük (<500 piksel); çözünürlük düşük."))
        low = [i for i in KEY_POINTS if v.visibility[i] < 0.5]
        if low and name == "Ön":
            issues.append(Issue("uyari", f"Ön fotoğrafta bazı eklem noktaları net değil ({len(low)} nokta)."))
    if side is not None:
        s_sh, s_hip = side.mid(SHOULDER_L, SHOULDER_R), side.mid(HIP_L, HIP_R)
        s_torso = s_hip[1] - s_sh[1]
        if s_torso > 0:
            if max(side.pt(WRIST_L)[1], side.pt(WRIST_R)[1]) > s_sh[1] + 0.35 * s_torso:
                issues.append(Issue("hata", "Yan fotoğrafta kollar aşağıda; bel/kalça derinliğini bozar. "
                                            "Kollar öne, omuz hizasında uzatılmalı."))
    if front is not None and side is not None:
        fsw = abs(front.pt(SHOULDER_L)[0] - front.pt(SHOULDER_R)[0])
        ssw = abs(side.pt(SHOULDER_L)[0] - side.pt(SHOULDER_R)[0])
        if fsw > 0 and ssw / fsw > 0.35:
            issues.append(Issue("uyari", "Yan fotoğraf tam profil görünmüyor (omuzlar ayrık)."))
    return issues


# ----------------------------------------------------------------- yardımcılar

def _side_y(front_ext: Extent, side_ext: Extent, y_front: float) -> float:
    """Ön görüntüdeki seviyeyi, boy oranı üzerinden yan görüntüye taşır."""
    return side_ext.y_at_fraction(front_ext.fraction_at_y(y_front))


def _side_depth(side: PoseResult, y: float, x_ref: float) -> float | None:
    r = horizontal_run(side.mask, y, x_ref)
    return None if r is None else float(r[1] - r[0] + 1)


def _lerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    return a + (b - a) * t


# ----------------------------------------------------------------- ana fonksiyon

def measure(front: PoseResult, side: PoseResult, height_cm: float) -> Result:
    res = Result(issues=quality_checks(front, side))
    if front is None or side is None:
        return res

    fe, se = person_extent(front.mask), person_extent(side.mask)
    sf, ss = height_cm / fe.height_px, height_cm / se.height_px
    res.scale_front, res.scale_side = sf, ss

    f_sh, f_hip = front.mid(SHOULDER_L, SHOULDER_R), front.mid(HIP_L, HIP_R)
    f_mouth = front.mid(MOUTH_L, MOUTH_R)
    torso = f_hip[1] - f_sh[1]
    if torso <= 0:
        res.issues.append(Issue("hata", "Ön fotoğrafta omuz–kalça sırası anlamsız; duruşu kontrol edin."))
        return res
    s_torso_x = side.mid(SHOULDER_L, SHOULDER_R)[0] * 0.5 + side.mid(HIP_L, HIP_R)[0] * 0.5

    def torso_site(site: str, y: float, note: str = "") -> None:
        r = horizontal_run(front.mask, y, f_sh[0] * 0.5 + f_hip[0] * 0.5)
        ys = _side_y(fe, se, y)
        d = _side_depth(side, ys, s_torso_x)
        if r is None or d is None:
            res.issues.append(Issue("uyari", f"{site} ölçülemedi."))
            return
        w = r[1] - r[0] + 1
        c = ellipse_circumference(w * sf, d * ss)
        res.measurements[site] = Measurement(site, c, w * sf, d * ss, y, ys, note)

    # Boyun: omuz–ağız arasında ön genişliğin en dar olduğu seviye (trapez eğimini dışlar);
    # yan görünümde aynı aralıkta en dar derinlik (çene/baş dışlanır).
    lo, hi = LEVELS["neck_search"]
    span = f_sh[1] - f_mouth[1]
    neck_x = f_mouth[0]
    best = None
    for y in np.arange(f_sh[1] - lo * span, f_sh[1] - hi * span, -1.0):
        r = horizontal_run(front.mask, y, neck_x)
        if r is not None and (best is None or r[1] - r[0] < best[0]):
            best = (r[1] - r[0] + 1, float(y))
    s_neck_x = side.mid(SHOULDER_L, SHOULDER_R)[0]
    ys_lo, ys_hi = sorted((_side_y(fe, se, f_sh[1] - lo * span), _side_y(fe, se, f_sh[1] - hi * span)))
    sbest = None
    for y in np.arange(ys_lo, ys_hi, 1.0):
        d = _side_depth(side, y, s_neck_x)
        if d is not None and (sbest is None or d < sbest[0]):
            sbest = (d, float(y))
    if best and sbest:
        w_cm, d_cm = best[0] * sf, sbest[0] * ss
        res.measurements["boyun"] = Measurement(
            "boyun", ellipse_circumference(w_cm, d_cm), w_cm, d_cm, best[1], sbest[1])
    else:
        res.issues.append(Issue("uyari", "boyun ölçülemedi."))

    # Bel
    y_waist = f_hip[1] - LEVELS["waist_from_hip"] * torso
    torso_site("bel", y_waist)
    r_w = horizontal_run(front.mask, y_waist, f_sh[0] * 0.5 + f_hip[0] * 0.5)
    ex = sorted((front.pt(ELBOW_L)[0], front.pt(ELBOW_R)[0]))
    if r_w is not None and (r_w[0] <= ex[0] or r_w[1] >= ex[1]):
        # bel kesiti dirsek hizasına kadar uzanıyorsa kol gövdeye yapışıktır
        res.issues.append(Issue("hata", "Bel hizasında kollar gövdeye değiyor; kollar gövdeden ayrık (A-duruşu) olmalı."))

    # Kalça: arama aralığında ön genişliği en büyük seviye
    lo, hi = LEVELS["hip_search"]
    best_y, best_w = None, -1.0
    for y in np.arange(f_hip[1] + lo * torso, f_hip[1] + hi * torso, 1.0):
        r = horizontal_run(front.mask, y, f_hip[0])
        if r is not None and r[1] - r[0] > best_w:
            best_w, best_y = r[1] - r[0], float(y)
    if best_y is not None:
        torso_site("kalca", best_y)

    # Uzuvlar
    def limb(site: str, a: int, b: int, t_range: tuple[float, float] | float, use_side: bool) -> None:
        pa, pb = front.pt(a), front.pt(b)
        axis = pb - pa
        seg = float(np.hypot(*axis))
        ts = [t_range] if isinstance(t_range, float) else list(np.linspace(t_range[0], t_range[1], 15))
        best = None
        for t in ts:
            c = _lerp(pa, pb, t)
            w = width_perpendicular(front.mask, (c[0], c[1]), (axis[0], axis[1]), max_len=seg)
            if w is not None and (best is None or w > best[0]):
                best = (w, c, t)
        if best is None:
            res.issues.append(Issue("uyari", f"{site} ölçülemedi."))
            return
        w_px, c, t_best = best
        w_cm = w_px * sf
        if use_side:
            ys = _side_y(fe, se, c[1])
            # yan görünümde aynı uzvun eksen üzerindeki x konumu
            sx = float(_lerp(side.pt(a), side.pt(b), t_best)[0])
            d = _side_depth(side, ys, sx)
            if d is not None:
                circ = ellipse_circumference(w_cm, d * ss)
                res.measurements[site] = Measurement(site, circ, w_cm, d * ss, float(c[1]), ys, "", float(c[0]))
                return
        res.measurements[site] = Measurement(
            site, math.pi * w_cm, w_cm, None, float(c[1]), None, "dairesel kesit varsayımı", float(c[0])
        )

    # Not: MediaPipe'ta "sol" kişinin solu; görüntüde sağ tarafta görünür.
    limb("ust_kol_sag", SHOULDER_R, ELBOW_R, LEVELS["arm_t"], use_side=False)
    limb("ust_kol_sol", SHOULDER_L, ELBOW_L, LEVELS["arm_t"], use_side=False)

    # Bacaklar: önde birbirine değiyorsa ya da yanda hizalı değilse ölçülmez.
    legs_ok = True
    for (ar, br, al, bl, t) in ((HIP_R, KNEE_R, HIP_L, KNEE_L, LEVELS["thigh_t"]),
                                (KNEE_R, ANKLE_R, KNEE_L, ANKLE_L, sum(LEVELS["calf_search"]) / 2)):
        cr, cl = _lerp(front.pt(ar), front.pt(br), t), _lerp(front.pt(al), front.pt(bl), t)
        r = horizontal_run(front.mask, cr[1], cr[0])
        if r is not None and r[0] <= cl[0] <= r[1]:
            legs_ok = False
    if not legs_ok:
        res.issues.append(Issue("uyari", "Ön fotoğrafta bacaklar birbirine değiyor; uyluk/baldır ölçülmedi. "
                                         "Ayaklar omuz genişliğinde açık olmalı."))
    s_leg = se.height_px
    if max(abs(side.pt(KNEE_L)[0] - side.pt(KNEE_R)[0]),
           abs(side.pt(ANKLE_L)[0] - side.pt(ANKLE_R)[0])) > 0.03 * s_leg:
        legs_ok = False
        res.issues.append(Issue("uyari", "Yan fotoğrafta bacaklar üst üste değil; uyluk/baldır ölçülmedi. "
                                         "Ayaklar birleşik ve dizler düz olmalı."))
    if legs_ok:
        limb("uyluk_sag", HIP_R, KNEE_R, LEVELS["thigh_t"], use_side=True)
        limb("uyluk_sol", HIP_L, KNEE_L, LEVELS["thigh_t"], use_side=True)
        limb("baldir_sag", KNEE_R, ANKLE_R, LEVELS["calf_search"], use_side=True)
        limb("baldir_sol", KNEE_L, ANKLE_L, LEVELS["calf_search"], use_side=True)
    return res


# ----------------------------------------------------------------- kalibrasyon

def load_calibration(path: Path | str | None) -> dict[str, tuple[float, float]]:
    """{site: [a, b]} → düzeltilmiş = a + b × ham. Dosya yoksa birim dönüşüm."""
    if path is None or not Path(path).exists():
        return {}
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {k: (float(v[0]), float(v[1])) for k, v in data.items() if not k.startswith("_")}


def apply_calibration(value: float, site: str, calib: dict[str, tuple[float, float]]) -> float:
    a, b = calib.get(site, (0.0, 1.0))
    return a + b * value


def indices(meas: dict[str, float], height_cm: float, weight_kg: float | None, sex: str) -> dict[str, float | None]:
    waist, hip, neck = meas.get("bel"), meas.get("kalca"), meas.get("boyun")
    out: dict[str, float | None] = {}
    out["vki"] = formulas.bmi(weight_kg, height_cm) if weight_kg else None
    out["bel_kalca_orani"] = formulas.waist_hip_ratio(waist, hip) if waist and hip else None
    out["bel_boy_orani"] = formulas.waist_height_ratio(waist, height_cm) if waist else None
    out["yag_yuzdesi_rfm_tahmini"] = formulas.rfm(height_cm, waist, sex) if waist else None
    out["yag_yuzdesi_navy_tahmini"] = (
        formulas.navy_body_fat(height_cm, neck, waist, hip, sex) if waist and neck else None
    )
    return out
