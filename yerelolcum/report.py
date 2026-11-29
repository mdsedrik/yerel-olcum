"""Sonuçların kaydı: JSON, CSV (hasta zaman serisi) ve kontrol görselleri."""
from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .measure import SITES, Result
from .pose import PoseResult

SITE_TR = {
    "boyun": "Boyun", "bel": "Bel", "kalca": "Kalça",
    "ust_kol_sag": "Üst kol (sağ)", "ust_kol_sol": "Üst kol (sol)",
    "uyluk_sag": "Uyluk (sağ)", "uyluk_sol": "Uyluk (sol)",
    "baldir_sag": "Baldır (sağ)", "baldir_sol": "Baldır (sol)",
}
INDEX_KEYS = ["vki", "bel_kalca_orani", "bel_boy_orani", "yag_yuzdesi_rfm_tahmini", "yag_yuzdesi_navy_tahmini"]


def overlay(view: PoseResult, lines: list[float], points: list[tuple[float, float]], path: Path) -> None:
    """Ölçüm seviyelerini (gövde: yatay çizgi, uzuv: daire) görüntüye çizer."""
    img = view.image.copy()
    tint = np.zeros_like(img)
    tint[view.mask] = (0, 180, 0)
    img = cv2.addWeighted(img, 1.0, tint, 0.35, 0)
    th = max(2, img.shape[0] // 600)
    for y in lines:
        yi = int(round(y))
        cv2.line(img, (0, yi), (img.shape[1] - 1, yi), (0, 0, 255), th)
    for x, y in points:
        cv2.circle(img, (int(round(x)), int(round(y))), 6 * th, (255, 0, 0), th)
    cv2.imwrite(str(path), img)


def save(
    out_dir: Path,
    patient: str,
    visit_date: str,
    inputs: dict,
    res: Result,
    calibrated: dict[str, float],
    idx: dict[str, float | None],
    front: PoseResult | None,
    side: PoseResult | None,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    run_dir = out_dir / patient / f"{visit_date}_{datetime.now().strftime('%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)

    data = {
        "hasta_kodu": patient,
        "vizit_tarihi": visit_date,
        "girdiler": inputs,
        "gecerli": res.ok,
        "sorunlar": [{"duzey": i.level, "mesaj": i.message} for i in res.issues],
        "olcumler_cm": {k: round(v, 1) for k, v in calibrated.items()},
        "ham_olcumler": {
            k: {
                "cevre_cm": round(m.circumference_cm, 2),
                "genislik_cm": round(m.width_cm, 2),
                "derinlik_cm": None if m.depth_cm is None else round(m.depth_cm, 2),
                "not": m.note,
            }
            for k, m in res.measurements.items()
        },
        "indeksler": {k: (None if v is None else round(v, 3)) for k, v in idx.items()},
        "olcek_cm_piksel": {"on": res.scale_front, "yan": res.scale_side},
        "uyari": "Araştırma prototipi. Ölçümler valide edilmemiştir; klinik karar için kullanılmamalıdır.",
    }
    (run_dir / "sonuc.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    torso = [m for m in res.measurements.values() if m.front_x is None]
    limbs = [m for m in res.measurements.values() if m.front_x is not None]
    for name, v in (("on.jpg", front), ("yan.jpg", side)):
        if v is not None:
            cv2.imwrite(str(run_dir / name), v.image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if front is not None:
        overlay(front, [m.front_y for m in torso], [(m.front_x, m.front_y) for m in limbs], run_dir / "kontrol_on.png")
    if side is not None:
        overlay(side, [m.side_y for m in res.measurements.values() if m.side_y is not None], [], run_dir / "kontrol_yan.png")

    # Tüm hastalar için tek CSV (zaman serisi / araştırma veri seti)
    csv_path = out_dir / "olcumler.csv"
    header = ["hasta_kodu", "vizit_tarihi", "gecerli", "boy_cm", "kilo_kg", "cinsiyet"] + \
             [f"{s}_cm" for s in SITES] + INDEX_KEYS
    row = [patient, visit_date, int(res.ok), inputs["boy_cm"], inputs.get("kilo_kg"), inputs["cinsiyet"]] + \
          [None if s not in calibrated else round(calibrated[s], 1) for s in SITES] + \
          [None if idx.get(k) is None else round(idx[k], 3) for k in INDEX_KEYS]
    new = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(header)
        w.writerow(row)
    return run_dir
