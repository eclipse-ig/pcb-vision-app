"""PASS/FAIL quality-inspection logic and structured inspection reports.

DISCLAIMER: the rule implemented here (FAIL if >= 1 defect above the confidence threshold)
is a demonstration-level rule for an academic project. It is NOT a certified industrial
quality-control standard (e.g. IPC-A-600 acceptability classes are not modelled).
"""
from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime

import numpy as np
import pandas as pd

from inference import Detection, PCBDetector, annotate
from preprocessing import ImageValidationError, dimension_warning
from utils import display_names

DISCLAIMER = ("Demonstration-level rule: a board FAILS if one or more defects are detected above the "
              "selected confidence threshold. This is not a certified industrial quality-control standard.")


@dataclass
class InspectionReport:
    image_name: str
    result: str                     # "PASS" or "FAIL"
    confidence_threshold: float
    total_defects: int
    defects_by_category: dict[str, int]
    average_confidence: float | None
    detections: list[dict]
    image_size: list[int]           # [width, height]
    inference_ms: float
    model: str
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    warnings: list[str] = field(default_factory=list)   # input problems (e.g. unusual image size)
    notes: list[str] = field(default_factory=list)      # processing information (e.g. template filter)
    template_filter: bool = False
    disclaimer: str = DISCLAIMER

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)


def decide(dets: list[Detection], conf: float) -> str:
    return "FAIL" if any(d.confidence >= conf for d in dets) else "PASS"


def build_report(image_name: str, img: np.ndarray, dets: list[Detection], conf: float,
                 inference_ms: float, model_name: str) -> InspectionReport:
    kept = [d for d in dets if d.confidence >= conf]
    counts = Counter(d.display_name for d in kept)
    # always list every category (0 when absent) so reports have a fixed schema
    by_cat = {name: counts.get(name, 0) for name in display_names().values()}
    warn = dimension_warning(img)
    return InspectionReport(
        image_name=image_name, result=decide(kept, conf), confidence_threshold=conf,
        total_defects=len(kept), defects_by_category=by_cat,
        average_confidence=round(float(np.mean([d.confidence for d in kept])), 4) if kept else None,
        detections=[d.to_dict() for d in kept], image_size=[int(img.shape[1]), int(img.shape[0])],
        inference_ms=round(inference_ms, 1), model=model_name, warnings=[warn] if warn else [])


def difference_mask(img: np.ndarray, template: np.ndarray) -> np.ndarray:
    """Binary mask of pixels where the tested image differs from its aligned defect-free template.

    Both images are Otsu-binarised, XOR-ed, and opened with a 3x3 kernel to suppress 1-px
    registration noise along copper edges.
    """
    import cv2

    if img.shape[:2] != template.shape[:2]:
        raise ImageValidationError(
            f"Template size {template.shape[1]}x{template.shape[0]} does not match image size "
            f"{img.shape[1]}x{img.shape[0]}; the template must be the aligned reference of the same tile.")

    def bw(x):
        g = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) if x.ndim == 3 else x
        return cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]

    diff = cv2.bitwise_xor(bw(img), bw(template))
    return cv2.morphologyEx(diff, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0


def box_diff_fraction(diff: np.ndarray, bbox_xyxy, pad: int = 2) -> float:
    """Fraction of template-differing pixels inside a box (enlarged by `pad` px, clipped to the image).

    Shared by the app (reference_filter) and evaluate.py so both apply exactly the same rule.
    """
    h, w = diff.shape
    x1, y1, x2, y2 = (int(round(float(v))) for v in bbox_xyxy)
    roi = diff[max(0, y1 - pad):min(h, y2 + pad), max(0, x1 - pad):min(w, x2 + pad)]
    return float(roi.mean()) if roi.size else 0.0


def reference_filter(dets: list[Detection], diff: np.ndarray, min_frac: float) -> list[Detection]:
    """Keep only detections whose box contains at least `min_frac` differing pixels.

    A real defect changes the copper pattern relative to the template; a designed feature
    (e.g. a drill hole that merely *looks* like a pin hole) does not.
    """
    return [d for d in dets if box_diff_fraction(diff, d.bbox_xyxy) >= min_frac]


def inspect_image(detector: PCBDetector, img: np.ndarray, image_name: str, conf: float | None = None,
                  binarize: bool = False, template: np.ndarray | None = None,
                  min_diff_frac: float | None = None) -> tuple[InspectionReport, np.ndarray]:
    """Full pipeline for one image: detect -> filter -> PASS/FAIL -> report + annotated image.

    If an aligned defect-free `template` is given, detections on regions identical to the template
    are discarded (reference-comparison filter).
    """
    conf = detector.default_conf if conf is None else conf
    t0 = time.perf_counter()
    dets = detector.predict(img, conf=conf, preprocess_binarize=binarize)
    notes = []
    if template is not None:
        frac = detector.default_min_diff if min_diff_frac is None else min_diff_frac
        n0 = len(dets)
        dets = reference_filter(dets, difference_mask(img, template), frac)
        notes.append(f"Template reference filter removed {n0 - len(dets)} detection(s) on regions identical "
                     f"to the defect-free template (min. {frac:.1%} differing pixels per box).")
    ms = (time.perf_counter() - t0) * 1000
    report = build_report(image_name, img, dets, conf, ms, detector.weights.name)
    report.notes.extend(notes)
    report.template_filter = template is not None
    return report, annotate(img, dets)


def batch_table(reports: list[InspectionReport]) -> pd.DataFrame:
    """Summary table used by the batch-inspection page and CSV export."""
    rows = []
    for r in reports:
        cats = ", ".join(f"{k} x{v}" for k, v in r.defects_by_category.items() if v) or "-"
        rows.append({"Image": r.image_name, "Result": r.result, "Total defects": r.total_defects,
                     "Defect categories": cats,
                     "Average confidence": r.average_confidence if r.average_confidence is not None else np.nan,
                     **{f"n_{k}": v for k, v in r.defects_by_category.items()},
                     "Inference (ms)": r.inference_ms})
    return pd.DataFrame(rows)
