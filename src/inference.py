"""YOLOv8 inference: load the trained detector, predict defects, draw annotated results.

CLI:
    python src/inference.py --source path/to/image.jpg
    python src/inference.py --source path/to/folder --conf 0.4
Annotated images and JSON reports are written to results/predictions/.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from preprocessing import ALLOWED_EXTENSIONS, CLASS_COLORS, binarize, load_image
from utils import display_names, get_logger, inference_thresholds, load_config, resolve, select_device

log = get_logger("inference")


class ModelNotFoundError(FileNotFoundError):
    pass


@dataclass
class Detection:
    class_id: int
    class_name: str
    display_name: str
    confidence: float
    bbox_xyxy: list[int]  # [x1, y1, x2, y2] in original image pixels

    def to_dict(self) -> dict:
        return asdict(self)


class PCBDetector:
    """Thin wrapper around an Ultralytics YOLO model with PCB-specific post-processing."""

    def __init__(self, weights: str | Path | None = None, device: str = "auto"):
        cfg = load_config()
        self.weights = resolve(weights or cfg["inference"]["weights"])
        if not self.weights.exists():
            raise ModelNotFoundError(
                f"Model checkpoint not found: {self.weights}\n"
                f"Train it first with:  python run.py train   (or python src/train.py)")
        from ultralytics import YOLO

        self.device = select_device(device)
        try:
            self.model = YOLO(str(self.weights))
        except Exception as err:  # corrupt / incompatible checkpoint
            raise RuntimeError(f"Failed to load checkpoint {self.weights}: {err}") from err
        self.names: dict[int, str] = self.model.names
        self.display = display_names(cfg)
        self.default_conf, self.default_min_diff = inference_thresholds(cfg)
        self.default_iou = cfg["inference"]["iou"]
        # warm-up pass so the first real inspection does not include CUDA/kernel initialisation time
        self.model.predict(np.zeros((640, 640, 3), np.uint8), imgsz=640, device=self.device, verbose=False)

    def predict(self, img_bgr: np.ndarray, conf: float | None = None, iou: float | None = None,
                preprocess_binarize: bool = False) -> list[Detection]:
        conf = self.default_conf if conf is None else conf
        iou = self.default_iou if iou is None else iou
        if not 0.0 <= conf <= 1.0:
            raise ValueError(f"Confidence threshold must be in [0, 1], got {conf}")
        src = binarize(img_bgr) if preprocess_binarize else img_bgr
        try:
            res = self.model.predict(src, conf=conf, iou=iou, imgsz=640, device=self.device, verbose=False)[0]
        except RuntimeError as err:
            if "out of memory" in str(err).lower() and self.device != "cpu":
                import torch

                torch.cuda.empty_cache()
                log.warning("CUDA OOM during inference - retrying on CPU.")
                self.device = "cpu"
                res = self.model.predict(src, conf=conf, iou=iou, imgsz=640, device="cpu", verbose=False)[0]
            else:
                raise
        dets = []
        if res.boxes is None or len(res.boxes) == 0:
            return dets  # empty prediction is a valid result (PASS)
        for xyxy, c, cls in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(),
                                res.boxes.cls.cpu().numpy().astype(int)):
            name = self.names[int(cls)]
            dets.append(Detection(int(cls), name, self.display.get(name, name), round(float(c), 4),
                                  [int(round(v)) for v in xyxy]))
        dets.sort(key=lambda d: d.confidence, reverse=True)
        return dets


def annotate(img_bgr: np.ndarray, dets: list[Detection], show_conf: bool = True) -> np.ndarray:
    """Draw boxes with class label + confidence. Line width scales with image size."""
    out = img_bgr.copy()
    h, w = out.shape[:2]
    lw = max(1, round(min(h, w) / 320))
    fs = max(0.4, min(h, w) / 1400)
    for d in dets:
        col = CLASS_COLORS[d.class_id % len(CLASS_COLORS)]
        x1, y1, x2, y2 = d.bbox_xyxy
        cv2.rectangle(out, (x1, y1), (x2, y2), col, lw + 1)
        label = f"{d.display_name} {d.confidence:.2f}" if show_conf else d.display_name
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        ty = y1 - 4 if y1 - th - 6 > 0 else y2 + th + 4
        cv2.rectangle(out, (x1, ty - th - 3), (x1 + tw + 4, ty + base - 1), col, -1)
        cv2.putText(out, label, (x1 + 2, ty - 1), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def iter_images(source: Path):
    if source.is_dir():
        yield from sorted(p for p in source.iterdir() if p.suffix.lower() in ALLOWED_EXTENSIONS)
    elif source.exists():
        yield source
    else:
        raise FileNotFoundError(f"Source not found: {source}")


def find_template(template_dir: Path, image: Path) -> Path | None:
    """Exact-name template lookup: '<stem>_temp.<ext>' first, then '<stem>.<ext>' (never the image itself)."""
    for name in (f"{image.stem}_temp", image.stem):
        for ext in sorted(ALLOWED_EXTENSIONS):
            for cand in (template_dir / f"{name}{ext}", template_dir / f"{name}{ext.upper()}"):
                if cand.exists() and cand.resolve() != image.resolve():
                    return cand
    return None


if __name__ == "__main__":
    from inspection import batch_table, inspect_image

    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--conf", type=float)
    ap.add_argument("--weights")
    ap.add_argument("--device", default="auto", help="'auto', 'cpu' or a CUDA index such as 0")
    ap.add_argument("--out", help="output folder (default: <project>/results/predictions/cli)")
    ap.add_argument("--template-dir", help="folder of aligned defect-free templates named <stem>_temp.<ext> or <stem>.<ext>")
    a = ap.parse_args()
    if a.conf is not None and not 0.0 < a.conf < 1.0:
        ap.error(f"--conf must be between 0 and 1, got {a.conf}")
    if a.template_dir and not Path(a.template_dir).is_dir():
        ap.error(f"--template-dir is not a folder: {a.template_dir}")
    det = PCBDetector(a.weights, a.device)
    out_dir = Path(a.out).resolve() if a.out else resolve("results/predictions/cli")
    out_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    for p in iter_images(Path(a.source)):
        try:
            img = load_image(p)
            template = None
            if a.template_dir:
                tpl_path = find_template(Path(a.template_dir), p)
                if tpl_path is None:
                    log.warning("%s: no template found in %s - inspecting without template filter.", p.name, a.template_dir)
                template = load_image(tpl_path) if tpl_path else None
            report, annotated = inspect_image(det, img, p.name, conf=a.conf, template=template)
        except Exception as e:  # report and continue with the remaining images
            log.error("Skipping %s: %s", p.name, e)
            continue
        reports.append(report)
        cv2.imwrite(str(out_dir / f"{p.stem}_annotated.png"), annotated)
        (out_dir / f"{p.stem}_report.json").write_text(report.to_json(), encoding="utf-8")
        log.info("%s -> %s (%d defects)", p.name, report.result, report.total_defects)
    if reports:
        csv_path = out_dir / "batch_inspection_report.csv"
        batch_table(reports).to_csv(csv_path, index=False)
        log.info("CSV report: %s", csv_path)
