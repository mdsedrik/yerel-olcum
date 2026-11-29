"""Ölçüleri önceden bilinen yapay silüetlerle ölçüm hattının testi."""
import math

import numpy as np
import pytest

from yerelolcum import formulas
from yerelolcum.geometry import ellipse_circumference, width_perpendicular
from yerelolcum.measure import indices, measure
from yerelolcum.pose import (
    ANKLE_L, ANKLE_R, ELBOW_L, ELBOW_R, HIP_L, HIP_R, KNEE_L, KNEE_R,
    MOUTH_L, MOUTH_R, SHOULDER_L, SHOULDER_R, WRIST_L, WRIST_R, PoseResult,
)

H, W = 1200, 700
TOP, BOTTOM = 100, 1099          # 1000 piksel = boy
HEIGHT_CM = 170.0
S = HEIGHT_CM / 1000.0           # cm / piksel

TORSO_W, TORSO_D = 200, 120
NECK_W, NECK_D = 60, 60
ARM_W = 40
THIGH_W, THIGH_D = 80, 90
CALF_W, CALF_D = 60, 70


def rect(m, y0, y1, x0, x1):
    m[y0:y1 + 1, x0:x1 + 1] = True


def make_view(front: bool, arms_touch: bool = False, legs_touch: bool = False,
              side_arms_down: bool = False) -> PoseResult:
    m = np.zeros((H, W), bool)
    pts = np.zeros((33, 2))
    cx = 350
    if front:
        rect(m, TOP, 179, cx - 50, cx + 49)                       # baş
        rect(m, 180, 299, cx - NECK_W // 2, cx + NECK_W // 2 - 1)  # boyun
        rect(m, 275, 299, cx - 80, cx + 79)                        # trapez eğimi (dışlanmalı)
        rect(m, 300, 649, cx - TORSO_W // 2, cx + TORSO_W // 2 - 1)  # gövde
        gap = 0 if arms_touch else 30
        for sgn in (-1, 1):                                        # kollar
            x_in = cx + sgn * (TORSO_W // 2 + gap)
            xa, xb = sorted((x_in, x_in + sgn * (ARM_W - 1)))
            rect(m, 300, 600, xa, xb)
            leg_c = cx + sgn * (THIGH_W // 2 if legs_touch else 60)  # bacaklar
            rect(m, 650, 849, leg_c - THIGH_W // 2, leg_c + THIGH_W // 2 - 1)
            rect(m, 850, BOTTOM, leg_c - CALF_W // 2, leg_c + CALF_W // 2 - 1)
        arm_c = {-1: cx - TORSO_W // 2 - gap - ARM_W / 2 + 0.5, 1: cx + TORSO_W // 2 + gap + ARM_W / 2 - 0.5}
        # kişinin sağı görüntünün solunda
        pts[ELBOW_R] = (arm_c[-1], 500); pts[ELBOW_L] = (arm_c[1], 500)
        pts[SHOULDER_R] = (arm_c[-1], 300); pts[SHOULDER_L] = (arm_c[1], 300)
        lx = THIGH_W // 2 if legs_touch else 60
        pts[HIP_R] = (cx - lx, 600); pts[HIP_L] = (cx + lx, 600)
        pts[KNEE_R] = (cx - lx, 850); pts[KNEE_L] = (cx + lx, 850)
        pts[ANKLE_R] = (cx - lx, 1050); pts[ANKLE_L] = (cx + lx, 1050)
    else:
        rect(m, TOP, 179, cx - 50, cx + 49)
        rect(m, 180, 299, cx - NECK_D // 2, cx + NECK_D // 2 - 1)
        rect(m, 300, 649, cx - TORSO_D // 2, cx + TORSO_D // 2 - 1)
        rect(m, 650, 849, cx - THIGH_D // 2, cx + THIGH_D // 2 - 1)
        rect(m, 850, BOTTOM, cx - CALF_D // 2, cx + CALF_D // 2 - 1)
        for i, y in ((SHOULDER_L, 300), (SHOULDER_R, 300), (ELBOW_L, 450), (ELBOW_R, 450), (HIP_L, 600),
                     (HIP_R, 600), (KNEE_L, 850), (KNEE_R, 850), (ANKLE_L, 1050), (ANKLE_R, 1050)):
            pts[i] = (cx, y)
        wy = 550 if side_arms_down else 300                       # kollar öne, omuz hizasında
        pts[WRIST_L] = (cx + 150, wy); pts[WRIST_R] = (cx + 150, wy)
    pts[MOUTH_L] = (cx + 10, 200); pts[MOUTH_R] = (cx - 10, 200)
    return PoseResult(np.zeros((H, W, 3), np.uint8), m, pts, np.ones(33), 1)


def test_ellipse_circle_is_exact():
    assert ellipse_circumference(10, 10) == pytest.approx(math.pi * 10)


def test_ellipse_known_value():
    # a=5, b=3 elips çevresi ≈ 25.527 (tam integral)
    assert ellipse_circumference(10, 6) == pytest.approx(25.527, abs=0.01)


def test_perpendicular_width_on_diagonal_bar():
    m = np.zeros((200, 200), bool)
    yy, xx = np.mgrid[:200, :200]
    m[np.abs(yy - xx) <= 10] = True       # 45° şerit
    w = width_perpendicular(m, (100, 100), (1, 1), 100)
    assert w == pytest.approx(21 / math.sqrt(2), rel=0.1)  # paralel doğrular arası mesafe


def test_full_pipeline_on_synthetic_person():
    res = measure(make_view(True), make_view(False), HEIGHT_CM)
    assert res.ok, res.issues
    m = {k: v.circumference_cm for k, v in res.measurements.items()}
    exp_torso = ellipse_circumference(TORSO_W * S, TORSO_D * S)
    assert m["bel"] == pytest.approx(exp_torso, rel=0.02)
    assert m["kalca"] == pytest.approx(exp_torso, rel=0.02)
    assert m["boyun"] == pytest.approx(math.pi * NECK_W * S, rel=0.02)
    for side in ("sag", "sol"):
        assert m[f"ust_kol_{side}"] == pytest.approx(math.pi * ARM_W * S, rel=0.05)
        assert m[f"uyluk_{side}"] == pytest.approx(ellipse_circumference(THIGH_W * S, THIGH_D * S), rel=0.03)
        assert m[f"baldir_{side}"] == pytest.approx(ellipse_circumference(CALF_W * S, CALF_D * S), rel=0.03)


def test_arms_touching_torso_is_rejected():
    res = measure(make_view(True, arms_touch=True), make_view(False), HEIGHT_CM)
    assert not res.ok
    assert any("kollar" in i.message for i in res.issues)


def test_missing_person_is_rejected():
    res = measure(None, make_view(False), HEIGHT_CM)
    assert not res.ok


def test_rfm():
    assert formulas.rfm(170, 85, "K") == pytest.approx(36.0)
    assert formulas.rfm(170, 85, "E") == pytest.approx(24.0)


def test_navy_plausible_range():
    bf = formulas.navy_body_fat(180, 40, 90, None, "E")
    assert 10 < bf < 25
    bf_k = formulas.navy_body_fat(165, 33, 80, 100, "K")
    assert 20 < bf_k < 40


def test_indices():
    idx = indices({"bel": 80, "kalca": 100, "boyun": 33}, 160, 64, "K")
    assert idx["vki"] == pytest.approx(25.0)
    assert idx["bel_kalca_orani"] == pytest.approx(0.8)
    assert idx["bel_boy_orani"] == pytest.approx(0.5)


def test_neck_ignores_trapezius_slope():
    res = measure(make_view(True), make_view(False), HEIGHT_CM)
    assert res.measurements["boyun"].width_cm == pytest.approx(NECK_W * S, rel=0.03)


def test_touching_legs_skip_leg_sites_but_keep_torso():
    res = measure(make_view(True, legs_touch=True), make_view(False), HEIGHT_CM)
    assert res.ok
    assert "bel" in res.measurements and "uyluk_sag" not in res.measurements
    assert any("bacaklar" in i.message for i in res.issues)


def test_side_arms_down_is_rejected():
    res = measure(make_view(True), make_view(False, side_arms_down=True), HEIGHT_CM)
    assert not res.ok
    assert any("Yan fotoğrafta kollar" in i.message for i in res.issues)
