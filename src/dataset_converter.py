"""Convert the original DeepPCB dataset into YOLO format.

DeepPCB layout (verified by inspection):
    PCBData/groupXXXXX/XXXXX/<id>_test.jpg     defective "tested" image (640x640)
    PCBData/groupXXXXX/XXXXX/<id>_temp.jpg     aligned defect-free template
    PCBData/groupXXXXX/XXXXX_not/<id>.txt      annotations, one defect per line:
                                               "x1 y1 x2 y2 type"  (absolute pixels, space-separated)
    PCBData/trainval.txt, PCBData/test.txt     official split (1000 / 500 pairs).
                                               Lines reference "<id>.jpg" - the real file is "<id>_test.jpg".

YOLO format written here:
    processed/images/<split>/<id>.jpg
    processed/labels/<split>/<id>.txt          "cls xc yc w h" normalised to [0, 1]

The official test list is kept as the held-out test set. The official trainval list is
split (seeded, reproducible) into train / val. The original data is never modified.
"""
from __future__ import annotations

import argparse
import csv
import random
import re
import shutil
from collections import Counter
from pathlib import Path

import cv2

from utils import (class_names, deeppcb_id_to_index, display_names, get_logger, load_config,
                   load_json, resolve, save_json, write_data_yaml)

log = get_logger("converter")
SPLITS = ("train", "val", "test")
NEG_SUFFIX = "_temp"  # file-name suffix of defect-free background images in images/train


def parse_split_file(path: Path) -> list[tuple[str, str]]:
    """Return [(image_rel, annotation_rel), ...] from trainval.txt / test.txt."""
    pairs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 2:
            if line.strip():
                raise ValueError(f"Unexpected line in {path.name}: {line!r}")
            continue
        pairs.append((parts[0], parts[1]))
    return pairs


def parse_annotation(path: Path, img_w: int, img_h: int) -> list[tuple[int, int, int, int, int]]:
    """Parse a DeepPCB annotation file -> list of (x1, y1, x2, y2, type). Validates every box."""
    boxes = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        parts = re.split(r"[\s,]+", line.strip())  # README says commas, files use spaces: accept both
        if len(parts) != 5:
            raise ValueError(f"{path}:{n}: expected 5 fields, got {line!r}")
        x1, y1, x2, y2, t = map(int, parts)
        if not (0 <= x1 < x2 <= img_w and 0 <= y1 < y2 <= img_h):
            raise ValueError(f"{path}:{n}: invalid box {line!r} for image {img_w}x{img_h}")
        boxes.append((x1, y1, x2, y2, t))
    return boxes


def to_yolo(box, img_w, img_h, id_map) -> tuple[int, float, float, float, float]:
    x1, y1, x2, y2, t = box
    if t not in id_map:
        raise ValueError(f"Unknown DeepPCB defect type {t}")
    return (id_map[t], (x1 + x2) / 2 / img_w, (y1 + y2) / 2 / img_h, (x2 - x1) / img_w, (y2 - y1) / img_h)


def convert(force: bool = False) -> dict:
    cfg = load_config()
    raw = resolve(cfg["dataset"]["raw_dir"])
    out = resolve(cfg["dataset"]["processed_dir"])
    complete = (out / "manifest.csv").exists() and (out / "dataset_summary.json").exists()
    want_neg = bool(cfg["dataset"].get("train_negatives", False))
    if complete and not force:
        have_neg = load_json(out / "dataset_summary.json").get("negative_images", {}).get("train", 0) > 0
        if have_neg != want_neg:  # config changed since the dataset was built
            if (raw / "trainval.txt").exists():
                log.warning("dataset.train_negatives=%s but the processed dataset was built with%s negatives "
                            "- rebuilding.", want_neg, "" if have_neg else "out")
                force = True
            else:
                log.warning("dataset.train_negatives=%s does not match the processed dataset, and the raw data "
                            "needed to rebuild it is missing.", want_neg)
    if complete and not force:  # works even without the raw data (e.g. a teammate's copy)
        log.info("Processed dataset already exists at %s (use --force to rebuild).", out)
        write_data_yaml(cfg)  # make sure data.yaml exists and points at the current location
        return {"skipped": True}
    if not raw.exists() or not (raw / "trainval.txt").exists():
        raise FileNotFoundError(
            f"DeepPCB not found at {raw}.\nDownload it with:\n"
            f"  git clone --depth 1 https://github.com/tangsanli5201/DeepPCB.git \"{raw.parent}\"")
    if out.exists():
        if not complete:
            log.warning("Processed dataset at %s is incomplete (interrupted run?) - rebuilding.", out)
        shutil.rmtree(out)

    id_map = deeppcb_id_to_index(cfg)
    names = class_names(cfg)

    trainval = parse_split_file(raw / "trainval.txt")
    test = parse_split_file(raw / "test.txt")
    overlap = {a for a, _ in trainval} & {a for a, _ in test}
    if overlap:
        raise RuntimeError(f"Official trainval/test lists overlap ({len(overlap)} items) - aborting.")

    rng = random.Random(cfg["seed"])
    shuffled = trainval[:]
    rng.shuffle(shuffled)
    n_val = round(len(shuffled) * cfg["dataset"]["val_fraction"])
    splits = {"val": sorted(shuffled[:n_val]), "train": sorted(shuffled[n_val:]), "test": test}

    use_negatives = want_neg
    manifest, stats, negatives = [], {s: Counter() for s in SPLITS}, Counter()
    for split, items in splits.items():
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        for img_rel, ann_rel in items:
            src_img = raw / img_rel.replace(".jpg", "_test.jpg")
            src_tmp = raw / img_rel.replace(".jpg", "_temp.jpg")
            src_ann = raw / ann_rel
            for p in (src_img, src_ann):
                if not p.exists():
                    raise FileNotFoundError(f"Missing file referenced by split list: {p}")
            img = cv2.imread(str(src_img), cv2.IMREAD_UNCHANGED)
            if img is None:
                raise IOError(f"Could not decode image {src_img}")
            h, w = img.shape[:2]
            boxes = parse_annotation(src_ann, w, h)
            stem = Path(img_rel).stem
            shutil.copy2(src_img, out / "images" / split / f"{stem}.jpg")
            with open(out / "labels" / split / f"{stem}.txt", "w", encoding="utf-8") as f:
                for b in boxes:
                    c, xc, yc, bw, bh = to_yolo(b, w, h, id_map)
                    f.write(f"{c} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")
                    stats[split][names[c]] += 1
            manifest.append({"split": split, "stem": stem, "group": img_rel.split("/")[0],
                             "test_image": str(src_img.relative_to(raw)).replace("\\", "/"),
                             "template_image": str(src_tmp.relative_to(raw)).replace("\\", "/"),
                             "annotation": ann_rel, "n_defects": len(boxes), "width": w, "height": h})
            if split == "train" and use_negatives:
                # defect-free template of the same board -> background image with an EMPTY label file
                if not src_tmp.exists():
                    raise FileNotFoundError(f"Missing template image: {src_tmp}")
                shutil.copy2(src_tmp, out / "images" / split / f"{stem}{NEG_SUFFIX}.jpg")
                (out / "labels" / split / f"{stem}{NEG_SUFFIX}.txt").write_text("", encoding="utf-8")
                negatives[split] += 1

    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest[0].keys()))
        writer.writeheader()
        writer.writerows(manifest)

    summary = {
        "images": {s: len(v) for s, v in splits.items()},
        "boxes_per_class": {s: dict(stats[s]) for s in SPLITS},
        "total_boxes": {s: sum(stats[s].values()) for s in SPLITS},
        # defect-free background images added to training (not counted in "images" above)
        "negative_images": {s: negatives[s] for s in SPLITS},
    }
    save_json(summary, out / "dataset_summary.json")  # written last: marks the conversion as complete
    write_data_yaml(cfg)
    log.info("Conversion complete: %s", summary["images"])
    return summary


def verify(n_samples: int = 6) -> dict:
    """Round-trip check (YOLO -> pixel boxes == original boxes) + visual sample grid."""
    import numpy as np

    cfg = load_config()
    raw = resolve(cfg["dataset"]["raw_dir"])
    out = resolve(cfg["dataset"]["processed_dir"])
    names = class_names(cfg)
    disp = display_names(cfg)
    id_map = deeppcb_id_to_index(cfg)
    with open(out / "manifest.csv", encoding="utf-8") as f:
        manifest = list(csv.DictReader(f))

    max_err, n_boxes = 0.0, 0
    for row in manifest:
        lbl = out / "labels" / row["split"] / f"{row['stem']}.txt"
        W, H = int(row.get("width") or 640), int(row.get("height") or 640)
        orig = parse_annotation(raw / row["annotation"], W, H)
        yolo = [list(map(float, l.split())) for l in lbl.read_text().splitlines() if l.strip()]
        if len(orig) != len(yolo):
            raise AssertionError(f"Box count mismatch for {row['stem']}")
        for (x1, y1, x2, y2, t), (c, xc, yc, w, h) in zip(orig, yolo):
            if id_map[t] != int(c):
                raise AssertionError(f"Class mismatch for {row['stem']}")
            rec = ((xc - w / 2) * W, (yc - h / 2) * H, (xc + w / 2) * W, (yc + h / 2) * H)
            max_err = max(max_err, *(abs(a - b) for a, b in zip(rec, (x1, y1, x2, y2))))
            n_boxes += 1
    log.info("Round-trip check passed for %d boxes; max coordinate error = %.4f px", n_boxes, max_err)
    neg = sorted((out / "images" / "train").glob(f"*{NEG_SUFFIX}.jpg"))
    for p in neg:  # background images must have an empty label file
        lbl = out / "labels" / "train" / f"{p.stem}.txt"
        if not lbl.exists() or lbl.read_text().strip():
            raise AssertionError(f"Negative image {p.name} must have an empty label file")
    for split in ("val", "test"):  # templates must never leak into the evaluation splits
        if any((out / "images" / split).glob(f"*{NEG_SUFFIX}.jpg")):
            raise AssertionError(f"Template images found in the {split} split")
    log.info("Negative (defect-free) training images: %d, all with empty labels", len(neg))

    # Visual check: draw the *converted* YOLO labels on random training images.
    from preprocessing import CLASS_COLORS

    rng = random.Random(cfg["seed"])
    samples = rng.sample([r for r in manifest if r["split"] == "train"], n_samples)
    tiles = []
    for row in samples:
        img = cv2.imread(str(out / "images" / "train" / f"{row['stem']}.jpg"), cv2.IMREAD_COLOR)
        H, W = img.shape[:2]
        for l in (out / "labels" / "train" / f"{row['stem']}.txt").read_text().splitlines():
            c, xc, yc, w, h = map(float, l.split())
            x1, y1 = int((xc - w / 2) * W), int((yc - h / 2) * H)
            x2, y2 = int((xc + w / 2) * W), int((yc + h / 2) * H)
            col = CLASS_COLORS[int(c)]
            cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
            cv2.putText(img, disp[names[int(c)]], (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
        cv2.putText(img, row["stem"], (6, H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        tiles.append(img)
    rows = [np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]
    grid = np.vstack(rows)
    grid_path = resolve("results/graphs/annotation_verification.jpg")
    grid_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(grid_path), cv2.resize(grid, None, fx=0.6, fy=0.6))
    log.info("Annotation visual check saved to %s", grid_path)
    plot_class_distribution(out / "dataset_summary.json")
    return {"boxes_checked": n_boxes, "max_error_px": max_err, "negative_images": len(neg), "grid": str(grid_path)}


def plot_class_distribution(summary_path: Path) -> Path:
    import json

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    summary = json.loads(summary_path.read_text())
    names = class_names()
    disp = display_names()
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(9, 4))
    for i, s in enumerate(SPLITS):
        vals = [summary["boxes_per_class"][s].get(n, 0) for n in names]
        ax.bar(x + (i - 1) * 0.27, vals, 0.27, label=f"{s} ({summary['images'][s]} images)")
    ax.set_xticks(x, [disp[n] for n in names])
    ax.set_ylabel("Annotated defects")
    ax.set_title("DeepPCB defect distribution per split")
    ax.legend()
    fig.tight_layout()
    path = resolve("results/graphs/class_distribution.png")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="rebuild the processed dataset")
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()
    if not args.verify_only:
        convert(force=args.force)
    print(verify())
