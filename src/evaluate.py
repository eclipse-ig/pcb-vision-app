"""Evaluate the trained YOLOv8 model on the held-out DeepPCB test split.

Produces (all from real model outputs, nothing hard-coded):
  results/reports/test_metrics.json       overall + per-class metrics
  results/reports/per_class_metrics.csv
  results/graphs/*.png                    loss curves, PR/F1 curves, confusion matrices, per-class bars
  results/predictions/*.jpg               ground truth vs prediction side-by-side samples

Two complementary views are reported:
  1. Ultralytics COCO-style metrics (conf=0.001): mAP@0.5, mAP@0.5:0.95, P/R at the max-F1 confidence.
  2. Operating-point metrics at the app's default confidence threshold (independent matcher):
     TP/FP/FN, Precision, Recall, F1 per class at IoU 0.5 and at IoU 0.33 (DeepPCB benchmark criterion).
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from utils import (SELECTED_THRESHOLDS, class_names, display_names, get_logger, load_config, resolve, save_json,
                   select_device, write_data_yaml)

log = get_logger("evaluate")


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU matrix between boxes a (N,4) and b (M,4) in xyxy format."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(br - tl, 0, None), axis=2)
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def read_gt(label_path: Path, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    rows = [list(map(float, l.split())) for l in label_path.read_text().splitlines() if l.strip()]
    if not rows:
        return np.zeros((0, 4)), np.zeros(0, int)
    r = np.array(rows)
    xc, yc, bw, bh = r[:, 1] * w, r[:, 2] * h, r[:, 3] * w, r[:, 4] * h
    return np.stack([xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2], 1), r[:, 0].astype(int)


def match(pred_boxes, pred_cls, pred_conf, gt_boxes, gt_cls, iou_thr, nc):
    """Greedy same-class matching (highest confidence first). Returns per-class TP, FP, FN and a
    confusion matrix (nc+1 x nc+1, last index = background) built with class-agnostic matching."""
    tp, fp, fn = np.zeros(nc, int), np.zeros(nc, int), np.zeros(nc, int)
    order = np.argsort(-pred_conf)
    pb, pc = pred_boxes[order], pred_cls[order]
    ious = box_iou(pb, gt_boxes)
    used = np.zeros(len(gt_boxes), bool)
    for i in range(len(pb)):
        cand = np.where((gt_cls == pc[i]) & ~used & (ious[i] >= iou_thr))[0] if len(gt_boxes) else []
        if len(cand):
            used[cand[np.argmax(ious[i, cand])]] = True
            tp[pc[i]] += 1
        else:
            fp[pc[i]] += 1
    for j in np.where(~used)[0]:
        fn[gt_cls[j]] += 1

    cm = np.zeros((nc + 1, nc + 1), int)  # rows = predicted, cols = true (Ultralytics convention)
    used = np.zeros(len(gt_boxes), bool)
    for i in range(len(pb)):
        if len(gt_boxes):
            iou_i = np.where(used, -1, ious[i])
            j = int(np.argmax(iou_i))
            if iou_i[j] >= iou_thr:
                used[j] = True
                cm[pc[i], gt_cls[j]] += 1
                continue
        cm[pc[i], nc] += 1          # false positive on background
    for j in np.where(~used)[0]:
        cm[nc, gt_cls[j]] += 1      # missed defect
    return tp, fp, fn, cm


def prf(tp, fp, fn):
    p = tp / np.maximum(tp + fp, 1)
    r = tp / np.maximum(tp + fn, 1)
    f1 = 2 * p * r / np.maximum(p + r, 1e-9)
    return p, r, f1


def collect_predictions(model, img_dir: Path, lbl_dir: Path, conf: float, iou_nms: float, device: str,
                        templates: dict[str, Path] | None = None) -> list[dict]:
    """Run the model once over a split. If `templates` (stem -> template path) is given, also store,
    for every predicted box, the fraction of pixels that differ from the defect-free template."""
    from inspection import box_diff_fraction, difference_mask

    out = []
    images = sorted(img_dir.glob("*.jpg"))
    for k in range(0, len(images), 16):
        batch = images[k:k + 16]
        preds = model.predict([str(p) for p in batch], conf=conf, iou=iou_nms, imgsz=640, device=device, verbose=False)
        for p, res in zip(batch, preds):
            h, w = res.orig_shape
            gb, gc = read_gt(lbl_dir / f"{p.stem}.txt", w, h)
            pb = res.boxes.xyxy.cpu().numpy()
            frac = None
            if templates is not None:
                tpl = cv2.imread(str(templates.get(p.stem, "")), cv2.IMREAD_COLOR)
                if tpl is None:
                    raise FileNotFoundError(f"Template for {p.stem} not found/readable: {templates.get(p.stem)}")
                diff = difference_mask(cv2.imread(str(p), cv2.IMREAD_COLOR), tpl)
                frac = np.array([box_diff_fraction(diff, b) for b in pb])
            out.append({"pb": pb, "pc": res.boxes.cls.cpu().numpy().astype(int),
                        "pf": res.boxes.conf.cpu().numpy(), "gb": gb, "gc": gc, "frac": frac})
    return out


def score(preds: list[dict], nc: int, min_frac: float | None = None):
    """Accumulate TP/FP/FN + confusion matrices at IoU 0.5 and 0.33 (DeepPCB criterion).
    With `min_frac`, boxes whose template-difference fraction is below it are discarded first."""
    results = {thr: [np.zeros(nc, int), np.zeros(nc, int), np.zeros(nc, int), np.zeros((nc + 1, nc + 1), int)]
               for thr in (0.5, 0.33)}
    n_fail_pred = n_correct = 0
    for d in preds:
        keep = np.ones(len(d["pb"]), bool) if min_frac is None else d["frac"] >= min_frac
        pb, pc, pf = d["pb"][keep], d["pc"][keep], d["pf"][keep]
        for thr, acc in results.items():
            for i, v in enumerate(match(pb, pc, pf, d["gb"], d["gc"], thr, nc)):
                acc[i] = acc[i] + v
        # image-level PASS/FAIL agreement (all DeepPCB test images contain >= 1 defect)
        pred_fail, true_fail = len(pb) > 0, len(d["gb"]) > 0
        n_fail_pred += pred_fail
        n_correct += pred_fail == true_fail
    return results, {"images": len(preds), "predicted_FAIL": int(n_fail_pred),
                     "true_FAIL": int(sum(len(d["gb"]) > 0 for d in preds)),
                     "image_level_accuracy": round(n_correct / max(len(preds), 1), 4)}


def summarise(results, names, disp) -> dict:
    out = {}
    for thr, (tp, fp, fn, cm) in results.items():
        p, r, f1 = prf(tp, fp, fn)
        P, R, F1 = prf(tp.sum(), fp.sum(), fn.sum())
        out[f"iou_{thr}"] = {
            "precision": float(P), "recall": float(R), "f1": float(F1),
            "tp": int(tp.sum()), "fp": int(fp.sum()), "fn": int(fn.sum()),
            "per_class": {disp[n]: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f1[i]),
                                    "tp": int(tp[i]), "fp": int(fp[i]), "fn": int(fn[i])} for i, n in enumerate(names)},
            "confusion_matrix": cm.tolist()}
    return out


def template_paths(split: str) -> dict[str, Path]:
    import csv

    cfg = load_config()
    raw = resolve(cfg["dataset"]["raw_dir"])
    with open(resolve(cfg["dataset"]["processed_dir"]) / "manifest.csv", encoding="utf-8") as f:
        return {r["stem"]: raw / r["template_image"] for r in csv.DictReader(f) if r["split"] == split}


def plot_training_curves(results_csv: Path, out_dir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = pd.read_csv(results_csv)
    df.columns = [c.strip() for c in df.columns]
    paths = []
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, loss in zip(axes, ("box_loss", "cls_loss", "dfl_loss")):
        ax.plot(df["epoch"], df[f"train/{loss}"], label="train", lw=2)
        if f"val/{loss}" in df:
            ax.plot(df["epoch"], df[f"val/{loss}"], label="validation", lw=2, ls="--")
        ax.set_title(loss.replace("_", " ").title())
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle("YOLOv8n training / validation losses")
    fig.tight_layout()
    paths.append(out_dir / "loss_curves.png")
    fig.savefig(paths[-1], dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    for col, lab in (("metrics/precision(B)", "Precision"), ("metrics/recall(B)", "Recall"),
                     ("metrics/mAP50(B)", "mAP@0.5"), ("metrics/mAP50-95(B)", "mAP@0.5:0.95")):
        if col in df:
            ax.plot(df["epoch"], df[col], label=lab, lw=2)
    ax.set_xlabel("epoch")
    ax.set_ylim(0, 1)
    ax.set_title("Validation metrics per epoch")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    paths.append(out_dir / "val_metrics_curves.png")
    fig.savefig(paths[-1], dpi=130)
    plt.close(fig)
    return paths


def plot_per_class(df: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics = ["precision", "recall", "f1", "mAP50", "mAP50-95"]
    x = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for i, m in enumerate(metrics):
        ax.bar(x + (i - 2) * 0.16, df[m], 0.16, label=m)
    ax.set_xticks(x, df["class"])
    ax.set_ylim(0, 1.05)
    ax.set_title("Per-class detection performance on the held-out test set")
    ax.legend(ncol=5, loc="lower center")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_cm(cm: np.ndarray, labels: list[str], out: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels + ["background"],
                yticklabels=labels + ["background"], ax=ax, cbar=False)
    ax.set_xlabel("True")
    ax.set_ylabel("Predicted")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def save_prediction_samples(model, img_dir: Path, lbl_dir: Path, out_dir: Path, conf: float, iou: float, device: str,
                            n: int = 8, seed: int = 42):
    from inference import Detection, annotate
    from preprocessing import CLASS_COLORS

    disp = display_names()
    names = class_names()
    rng = np.random.default_rng(seed)
    imgs = sorted(img_dir.glob("*.jpg"))
    picks = [imgs[i] for i in rng.choice(len(imgs), size=min(n, len(imgs)), replace=False)]
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*_gt_vs_pred.jpg"):  # remove samples from previous runs/models
        old.unlink()
    for p in picks:
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        res = model.predict(img, conf=conf, iou=iou, imgsz=640, device=device, verbose=False)[0]
        dets = [Detection(int(c), names[int(c)], disp[names[int(c)]], float(s), [int(v) for v in b])
                for b, s, c in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(), res.boxes.cls.cpu().numpy())]
        gt_img = img.copy()
        gb, gc = read_gt(lbl_dir / f"{p.stem}.txt", img.shape[1], img.shape[0])
        for b, c in zip(gb.astype(int), gc):
            cv2.rectangle(gt_img, tuple(b[:2]), tuple(b[2:]), CLASS_COLORS[c], 2)
            cv2.putText(gt_img, disp[names[c]], (b[0], max(12, b[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, CLASS_COLORS[c], 1)
        pred_img = annotate(img, dets)
        for im, t in ((gt_img, f"Ground truth ({len(gb)})"), (pred_img, f"Prediction ({len(dets)}) conf>={conf}")):
            cv2.putText(im, t, (8, 628), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
        sep = np.full((img.shape[0], 8, 3), 128, np.uint8)
        cv2.imwrite(str(out_dir / f"{p.stem}_gt_vs_pred.jpg"), np.hstack([gt_img, sep, pred_img]))


def _mean_f1_threshold(model, data_yaml: Path, device: str, ec: dict) -> tuple[float, float]:
    """Confidence that maximises the mean F1 over classes on the validation split (rounded to 0.05)."""
    m = model.val(data=str(data_yaml), split="val", conf=ec["conf"], iou=ec["iou"], imgsz=640, batch=8,
                  device=device, plots=False, verbose=False, project=str(resolve("results")), name="val_eval",
                  exist_ok=True)
    mean_f1 = np.asarray(m.box.f1_curve).mean(0)
    px = np.asarray(m.box.px)
    conf = float(np.clip(round(px[int(mean_f1.argmax())] / 0.05) * 0.05, 0.05, 0.95))
    return round(conf, 2), float(mean_f1.max())


def _keep_conf(preds: list[dict], c: float) -> list[dict]:
    """Predictions made at a low confidence, restricted to conf >= c. Because NMS keeps the highest-scoring
    box first, this equals running the model at conf=c."""
    out = []
    for d in preds:
        k = d["pf"] >= c
        out.append({**d, "pb": d["pb"][k], "pc": d["pc"][k], "pf": d["pf"][k],
                    "frac": None if d["frac"] is None else d["frac"][k]})
    return out


def template_max_conf(model, paths: list[Path], conf: float, iou_nms: float, device: str) -> np.ndarray:
    """Highest detection confidence on each defect-free image (0 if nothing is detected).
    A clean board PASSes at threshold c exactly when its value is < c."""
    out = []
    for k in range(0, len(paths), 16):
        for res in model.predict([str(p) for p in paths[k:k + 16]], conf=conf, iou=iou_nms, imgsz=640,
                                 device=device, verbose=False):
            out.append(float(res.boxes.conf.max()) if len(res.boxes) else 0.0)
    return np.asarray(out)


def select_threshold_on_val(model, data_yaml: Path, device: str, ec: dict, iou_nms: float,
                            val_tpl: dict[str, Path] | None) -> dict:
    """Pick the deployment confidence threshold on the VALIDATION split only.

    objective 'f1_x_pass_rate' (default): maximise  F1(defective val boards, IoU 0.5) x PASS rate(clean val
    templates), so both missed defects and false FAILs on good boards count.
    objective 'f1' (or no templates available): maximise the mean per-class F1 on defective boards only."""
    objective = ec.get("threshold_objective", "f1_x_pass_rate")
    if objective == "f1_x_pass_rate" and not val_tpl:
        log.warning("No validation templates available - falling back to F1-only threshold selection.")
        objective = "f1"
    if objective == "f1":
        conf, f1 = _mean_f1_threshold(model, data_yaml, device, ec)
        return {"conf": conf, "objective": "f1", "val_mean_f1_at_conf": f1}
    if objective != "f1_x_pass_rate":
        raise ValueError(f"evaluate.threshold_objective must be 'f1_x_pass_rate' or 'f1', got {objective!r}")

    names = class_names()
    root = resolve(load_config()["dataset"]["processed_dir"])
    low = 0.05
    preds = collect_predictions(model, root / "images" / "val", root / "labels" / "val", low, iou_nms, device)
    tpl_max = template_max_conf(model, [val_tpl[s] for s in sorted(val_tpl)], low, iou_nms, device)
    curve = []
    for c in np.round(np.arange(0.05, 0.951, 0.05), 2):
        tp, fp, fn, _ = score(_keep_conf(preds, c), len(names))[0][0.5]
        p, r, f1 = prf(tp.sum(), fp.sum(), fn.sum())
        pass_rate = float((tpl_max < c).mean())
        curve.append({"conf": float(c), "f1": float(f1), "precision": float(p), "recall": float(r),
                      "pass_rate": pass_rate, "objective": float(f1) * pass_rate})
    best = max(curve, key=lambda d: (round(d["objective"], 4), d["f1"], -d["conf"]))
    return {"conf": best["conf"], "objective": "f1_x_pass_rate", "val_f1_at_conf": best["f1"],
            "val_recall_at_conf": best["recall"], "val_pass_rate_at_conf": best["pass_rate"],
            "val_templates": len(tpl_max), "curve": curve}


def plot_threshold_selection(curve: list[dict], chosen: float, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    c = [d["conf"] for d in curve]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(c, [d["f1"] for d in curve], label="F1 on defective val boards")
    ax.plot(c, [d["recall"] for d in curve], ":", label="Recall on defective val boards")
    ax.plot(c, [d["pass_rate"] for d in curve], label="PASS rate on clean val boards")
    ax.plot(c, [d["objective"] for d in curve], "k--", label="Objective = F1 x PASS rate")
    ax.axvline(chosen, color="red", lw=1)
    ax.text(chosen, 0.02, f" chosen {chosen:.2f}", color="red")
    ax.set_xlabel("Confidence threshold")
    ax.set_ylim(0, 1.02)
    ax.set_title("Threshold selection on the validation split")
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def evaluate(weights: str | None = None, device: str = "auto") -> dict:
    from ultralytics import YOLO

    cfg = load_config()
    ec = cfg["evaluate"]
    weights = resolve(weights or cfg["inference"]["weights"])
    if not weights.exists():
        raise FileNotFoundError(f"No checkpoint at {weights}. Train first: python src/train.py")
    data_yaml = write_data_yaml(cfg)  # regenerated so it always points at the current project location
    root = Path(yaml.safe_load(data_yaml.read_text())["path"])
    img_dir, lbl_dir = root / "images" / ec["split"], root / "labels" / ec["split"]
    if not any(img_dir.glob("*.jpg")):
        raise FileNotFoundError(f"No test images in {img_dir}. Run python src/dataset_converter.py")

    device = select_device(device)
    graphs, reports = resolve("results/graphs"), resolve("results/reports")
    graphs.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    names, disp = class_names(), display_names()
    nc = len(names)
    model = YOLO(str(weights))

    # ---- 1. Ultralytics COCO-style evaluation on the TEST split (never seen in training) ----
    val_dir = resolve("results/test_eval")
    m = model.val(data=str(data_yaml), split=ec["split"], conf=ec["conf"], iou=ec["iou"], imgsz=640,
                  batch=8, device=device, plots=True, project=str(val_dir.parent), name=val_dir.name,
                  exist_ok=True, verbose=False)
    box = m.box
    per_class = []
    ap_idx = list(box.ap_class_index)
    for i, n in enumerate(names):
        if i not in ap_idx:  # class absent from this split: no AP can be computed
            log.warning("Class '%s' has no ground-truth boxes in the %s split.", n, ec["split"])
            continue
        k = ap_idx.index(i)
        p, r = float(box.p[k]), float(box.r[k])
        per_class.append({"class": disp[n], "precision": p, "recall": r, "f1": 2 * p * r / max(p + r, 1e-9),
                          "mAP50": float(box.ap50[k]), "mAP50-95": float(box.ap[k])})
    for f in ("confusion_matrix.png", "confusion_matrix_normalized.png", "BoxPR_curve.png", "BoxF1_curve.png",
              "BoxP_curve.png", "BoxR_curve.png", "PR_curve.png", "F1_curve.png", "P_curve.png", "R_curve.png"):
        if (Path(m.save_dir) / f).exists():
            shutil.copy2(Path(m.save_dir) / f, graphs / f"test_{f.replace('Box', '')}")

    # ---- 2. Operating-point evaluation ----
    # The deployment threshold is selected on the VALIDATION split, never on test data.
    iou_nms = cfg["inference"]["iou"]
    test_tpl, val_tpl = template_paths(ec["split"]), template_paths("val")
    have_templates = bool(test_tpl) and all(p.exists() for p in list(test_tpl.values()) + list(val_tpl.values()))
    if not have_templates:
        log.warning("Raw DeepPCB template images not found (dataset/raw) - template-filter and defect-free "
                    "PASS-rate analyses are skipped. Download the raw dataset to include them.")
    selection = select_threshold_on_val(model, data_yaml, device, ec, iou_nms, val_tpl if have_templates else None)
    op_conf = selection["conf"]
    if "curve" in selection:
        plot_threshold_selection(selection["curve"], op_conf, graphs / "threshold_selection.png")
        log.info("Validation-selected confidence threshold: %.2f (val F1 %.4f, val clean-board PASS rate %.3f)",
                 op_conf, selection["val_f1_at_conf"], selection["val_pass_rate_at_conf"])
    else:
        log.info("Validation-selected confidence threshold: %.2f (val mean F1 %.4f)", op_conf,
                 selection["val_mean_f1_at_conf"])
    test_preds = collect_predictions(model, img_dir, lbl_dir, op_conf, iou_nms, device,
                                     test_tpl if have_templates else None)
    op, img_level = score(test_preds, nc)
    op_summary = summarise(op, names, disp)
    for thr, (_, _, _, cm) in op.items():
        plot_cm(cm, [disp[n] for n in names], graphs / f"confusion_matrix_conf{op_conf}_iou{thr}.png",
                f"Test confusion matrix (conf>={op_conf}, IoU>={thr})")

    template_summary, defect_free, best_frac, tf_f1 = None, None, None, None
    if have_templates:
        # ---- 2b. Optional template-reference filter (DeepPCB provides aligned defect-free templates) ----
        # min_frac is chosen on the VALIDATION split, then applied once to the test split.
        val_preds = collect_predictions(model, root / "images" / "val", root / "labels" / "val", op_conf, iou_nms,
                                        device, val_tpl)
        cands = [0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08]
        frac_f1 = {c: summarise(score(val_preds, nc, c)[0], names, disp)["iou_0.5"]["f1"] for c in cands}
        best_frac = max(cands, key=lambda c: (round(frac_f1[c], 4), c))
        tf_res, tf_img = score(test_preds, nc, best_frac)
        template_summary = {"min_diff_frac": best_frac, "val_f1_by_min_frac": frac_f1,
                            **summarise(tf_res, names, disp), "image_level": tf_img}
        plot_cm(tf_res[0.5][3], [disp[n] for n in names], graphs / "confusion_matrix_template_filter.png",
                f"Test confusion matrix with template filter (conf>={op_conf}, IoU>=0.5)")
        log.info("Template filter: min_frac=%.3f -> test F1 %.4f (without: %.4f)", best_frac,
                 template_summary["iou_0.5"]["f1"], op_summary["iou_0.5"]["f1"])
        tf_f1 = frac_f1[best_frac]

        # ---- 2c. PASS side: the defect-free templates of the test boards should all PASS ----
        from collections import Counter

        tpl_items = sorted(template_paths(ec["split"]).items())
        tpl_paths = [p for _, p in tpl_items]
        n_false_fail, n_false_dets = 0, 0
        grp_fail, grp_tot, fp_cls = Counter(), Counter(), Counter()
        for k in range(0, len(tpl_items), 16):
            chunk = tpl_items[k:k + 16]
            for (stem, _), res in zip(chunk, model.predict([str(p) for _, p in chunk], conf=op_conf, iou=iou_nms,
                                                           imgsz=640, device=device, verbose=False)):
                group = "group" + stem[:5]
                grp_tot[group] += 1
                grp_fail[group] += len(res.boxes) > 0
                fp_cls.update(disp[names[c]] for c in res.boxes.cls.int().tolist())
                n_false_dets += len(res.boxes)
                n_false_fail += len(res.boxes) > 0
        defect_free = {"images": len(tpl_paths), "false_FAIL": int(n_false_fail), "false_detections": int(n_false_dets),
                       "PASS_rate": round(1 - n_false_fail / max(len(tpl_paths), 1), 4),
                       "false_FAIL_by_group": {g: f"{grp_fail[g]}/{grp_tot[g]}" for g in sorted(grp_tot)},
                       "false_detections_by_class": dict(fp_cls.most_common()),
                       "note": "Aligned defect-free template images of the test boards (no template filter applicable)."}
        log.info("Defect-free templates: %d/%d PASS", len(tpl_paths) - n_false_fail, len(tpl_paths))


    # Deployed thresholds (read by the app/CLI when config.yaml says 'auto')
    sel = {**selection, "selected_on": "val", "weights": weights.name}
    if best_frac is not None:
        sel.update(template_min_diff=best_frac, val_f1_with_template_filter=tf_f1)
    save_json(sel, resolve(SELECTED_THRESHOLDS))

    mp, mr = float(box.mp), float(box.mr)
    metrics = {
        "split": ec["split"], "weights": weights.name,
        "n_images": img_level["images"],
        "coco_style": {"precision": mp, "recall": mr, "f1": 2 * mp * mr / max(mp + mr, 1e-9),
                       "mAP50": float(box.map50), "mAP50-95": float(box.map),
                       "note": "P/R/F1 at the confidence maximising mean F1 (Ultralytics convention); mAP over all thresholds."},
        "threshold_selection": {k: v for k, v in selection.items() if k != "curve"},
        "operating_point": {"conf": op_conf, **op_summary},
        "template_filter": template_summary,
        "image_level": img_level,
        "defect_free_templates": defect_free,
        "speed_ms_per_image": {k: round(v, 2) for k, v in m.speed.items()},
        "per_class": per_class,
    }
    save_json(metrics, reports / "test_metrics.json")
    pc_df = pd.DataFrame(per_class)
    pc_df.to_csv(reports / "per_class_metrics.csv", index=False, float_format="%.4f")
    plot_per_class(pc_df, graphs / "per_class_performance.png")

    # ---- 3. Training curves (from the training run's results.csv) ----
    # curves of the run that produced the deployed checkpoint (recorded by train.py)
    ts_path = resolve("results/reports/training_summary.json")
    run_dir = resolve(cfg["train"]["project"]) / cfg["train"]["name"]
    if ts_path.exists():
        run_dir = resolve(json.loads(ts_path.read_text())["run_dir"])
    if (run_dir / "results.csv").exists():
        plot_training_curves(run_dir / "results.csv", graphs)
        for f in ("results.png", "labels.jpg"):
            if (run_dir / f).exists():
                shutil.copy2(run_dir / f, graphs / f"train_{f}")
    else:
        log.warning("Training results.csv not found in %s - training curves skipped.", run_dir)

    # ---- 4. Qualitative samples ----
    save_prediction_samples(model, img_dir, lbl_dir, resolve("results/predictions"), op_conf, iou_nms, device,
                            seed=cfg["seed"])
    log.info("mAP50=%.4f mAP50-95=%.4f P=%.4f R=%.4f", box.map50, box.map, mp, mr)
    return metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    r = evaluate(a.weights, a.device)
    print({k: r[k] for k in ("coco_style", "image_level")})
