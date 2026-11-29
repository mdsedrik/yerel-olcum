"""Tek bir ölçüm çalıştırmasının ortak akışı (komut satırı ve arayüz kullanır)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from . import __version__
from .measure import Result, apply_calibration, indices, load_calibration, measure
from .pose import PoseDetector, PoseResult
from .report import save


@dataclass
class RunOutput:
    run_dir: Path
    result: Result
    calibrated: dict[str, float]
    indices: dict[str, float | None]
    front: PoseResult | None
    side: PoseResult | None


def run(
    detector: PoseDetector,
    front_path: Path,
    side_path: Path,
    height_cm: float,
    weight_kg: float | None,
    sex: str,
    patient: str,
    visit_date: str,
    out_dir: Path,
    calibration_path: Path | None,
) -> RunOutput:
    front = detector.detect(front_path)
    side = detector.detect(side_path)
    res = measure(front, side, height_cm)
    calib = load_calibration(calibration_path)
    calibrated = {k: apply_calibration(m.circumference_cm, k, calib) for k, m in res.measurements.items()}
    idx = indices(calibrated, height_cm, weight_kg, sex)
    inputs = {"on": Path(front_path).name, "yan": Path(side_path).name, "boy_cm": height_cm,
              "kilo_kg": weight_kg, "cinsiyet": sex, "kalibrasyon": bool(calib), "surum": __version__}
    run_dir = save(out_dir, patient, visit_date, inputs, res, calibrated, idx, front, side)
    return RunOutput(run_dir, res, calibrated, idx, front, side)
