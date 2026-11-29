"""Komut satırı arayüzü.

Örnek:
    python -m yerelolcum --on on.jpg --yan yan.jpg --boy 172 --kilo 81 \
        --cinsiyet K --hasta H001 --tarih 2026-11-29
"""
from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

from . import __version__
from .measure import apply_calibration, indices, load_calibration, measure
from .pose import DEFAULT_MODEL, PoseDetector
from .report import SITE_TR, save


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="yerelolcum", description="Ön ve yan fotoğraftan yerel vücut ölçümü (araştırma prototipi).")
    p.add_argument("--on", required=True, type=Path, help="Ön fotoğraf")
    p.add_argument("--yan", required=True, type=Path, help="Yan (profil) fotoğraf")
    p.add_argument("--boy", required=True, type=float, help="Boy (cm), stadiometre ile")
    p.add_argument("--kilo", type=float, help="Kilo (kg)")
    p.add_argument("--cinsiyet", required=True, choices=["E", "K"], help="E: erkek, K: kadın")
    p.add_argument("--hasta", required=True, help="Hasta kodu (kimlik bilgisi YAZMAYIN, ör. H001)")
    p.add_argument("--tarih", default=date.today().isoformat(), help="Vizit tarihi (YYYY-AA-GG)")
    p.add_argument("--cikti", type=Path, default=Path("veri"), help="Çıktı klasörü (varsayılan: veri/)")
    p.add_argument("--kalibrasyon", type=Path, default=Path("kalibrasyon.json"), help="Kalibrasyon dosyası (isteğe bağlı)")
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Pose modeli (.task)")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    if not 100 <= a.boy <= 230:
        print("Boy 100–230 cm arasında olmalı.", file=sys.stderr)
        return 2

    with PoseDetector(a.model) as det:
        front = det.detect(a.on)
        side = det.detect(a.yan)

    res = measure(front, side, a.boy)
    calib = load_calibration(a.kalibrasyon)
    calibrated = {k: apply_calibration(m.circumference_cm, k, calib) for k, m in res.measurements.items()}
    idx = indices(calibrated, a.boy, a.kilo, a.cinsiyet)
    inputs = {"on": a.on.name, "yan": a.yan.name, "boy_cm": a.boy, "kilo_kg": a.kilo, "cinsiyet": a.cinsiyet,
              "kalibrasyon": bool(calib), "surum": __version__}
    run_dir = save(a.cikti, a.hasta, a.tarih, inputs, res, calibrated, idx, front, side)

    for i in res.issues:
        print(f"[{i.level.upper()}] {i.message}")
    if res.ok:
        print("\nÖlçümler (cm):")
        for k, v in calibrated.items():
            print(f"  {SITE_TR[k]:<16} {v:6.1f}")
        print("\nİndeksler (tahmin):")
        for k, v in idx.items():
            if v is not None:
                print(f"  {k:<26} {v:6.2f}")
    else:
        print("\nÖlçüm GEÇERSİZ: yukarıdaki hataları düzeltip fotoğrafları yeniden çekin.")
    print(f"\nKayıt: {run_dir}")
    print("Not: Araştırma prototipi; ölçümler valide edilmemiştir.")
    return 0 if res.ok else 1
