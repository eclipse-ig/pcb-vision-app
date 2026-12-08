"""Before/after comparison for the "false FAIL on clean boards" fix.

Reads the test_metrics.json saved for each variant in results/reports/ablation/<variant>/ and writes
results/reports/ablation_summary.json (shown on the app's Model Performance page) and
results/graphs/ablation_comparison.png. Nothing is typed in by hand.

    A_baseline              trained on defective boards only, threshold = max mean F1 on val
    B_selection_only        same model, threshold = max F1 x clean-board PASS rate on val
    C_negatives_selection   retrained with the train-split templates as negatives + new selection

Usage:  python src/compare_runs.py
"""
from __future__ import annotations

from utils import get_logger, load_json, resolve, save_json

log = get_logger("compare")

VARIANTS = [
    ("A_baseline", "A. Baseline", "defective only", "max mean F1"),
    ("B_selection_only", "B. + new threshold selection", "defective only", "max F1 × PASS rate"),
    ("C_negatives_selection", "C. + clean-board negatives (final)", "defective + 850 clean", "max F1 × PASS rate"),
]


def main() -> dict:
    rows = []
    for folder, label, data, objective in VARIANTS:
        path = resolve(f"results/reports/ablation/{folder}/test_metrics.json")
        if not path.exists():
            log.warning("%s missing - variant skipped", path)
            continue
        m = load_json(path)
        op, df = m["operating_point"], m.get("defect_free_templates") or {}
        o = op["iou_0.5"]
        rows.append({"Variant": label, "Training data": data, "Threshold rule": objective, "Threshold": op["conf"],
                     "Precision": o["precision"], "Recall": o["recall"], "F1": o["f1"],
                     "Missed defects (FN)": o["fn"], "False alarms (FP)": o["fp"],
                     "Clean-board PASS rate": df.get("PASS_rate"), "Clean boards falsely FAIL": df.get("false_FAIL"),
                     "mAP@0.5": m["coco_style"]["mAP50"]})
    if not rows:
        raise FileNotFoundError("No ablation results found in results/reports/ablation/")
    summary = {"rows": rows,
               "note": "All variants are evaluated on the same 500 held-out test images and their 500 defect-free "
                       "templates; thresholds are always chosen on the validation split. Precision/recall/F1 are at "
                       "the deployed threshold without the template filter. mAP@0.5 does not depend on the threshold."}
    save_json(summary, resolve("results/reports/ablation_summary.json"))
    plot(rows)
    for r in rows:
        log.info("%-36s conf=%.2f R=%.3f F1=%.3f PASS=%s", r["Variant"], r["Threshold"], r["Recall"], r["F1"],
                 r["Clean-board PASS rate"])
    return summary


def plot(rows: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    keys = ["Recall", "F1", "Clean-board PASS rate"]
    x = np.arange(len(keys))
    w = 0.8 / len(rows)
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, r in enumerate(rows):
        vals = [r[k] or 0 for k in keys]
        bars = ax.bar(x + (i - (len(rows) - 1) / 2) * w, vals, w, label=r["Variant"])
        ax.bar_label(bars, fmt="%.3f", fontsize=7, padding=2)
    ax.set_xticks(x, keys)
    ax.set_ylim(0.5, 1.05)
    ax.set_title("Test split: effect of the false-FAIL fixes")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    out = resolve("results/graphs/ablation_comparison.png")
    fig.savefig(out, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
