"""Fine-tune a COCO-pretrained YOLOv8n on DeepPCB (transfer learning).

Usage:
    python src/train.py                 # uses config/config.yaml
    python src/train.py --epochs 5      # quick smoke run
    python src/train.py --device cpu    # force CPU

GPU out-of-memory is handled by halving the batch size and retrying; if the batch falls
below train.min_batch, training falls back to the CPU.
"""
from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

from utils import get_logger, load_config, resolve, save_json, select_device, set_seed, write_data_yaml

log = get_logger("train")


def _is_oom(err: BaseException) -> bool:
    import torch

    return isinstance(err, torch.cuda.OutOfMemoryError) or "out of memory" in str(err).lower()


def check_dataset(data_yaml: Path) -> None:
    import yaml

    if not data_yaml.exists():
        raise FileNotFoundError(f"{data_yaml} not found. Build the dataset first:\n  python src/dataset_converter.py")
    root = Path(yaml.safe_load(data_yaml.read_text())["path"])
    for split in ("train", "val"):
        imgs = list((root / "images" / split).glob("*.jpg"))
        if not imgs:
            raise FileNotFoundError(f"No images in {root / 'images' / split}. Run: python src/dataset_converter.py --force")
        log.info("%s: %d images", split, len(imgs))


def train(epochs: int | None = None, device: str | None = None, batch: int | None = None) -> dict:
    import torch
    from ultralytics import YOLO

    cfg = load_config()
    tc = cfg["train"]
    set_seed(cfg["seed"])
    data_yaml = write_data_yaml(cfg)  # regenerated so it always points at the current project location
    check_dataset(data_yaml)

    device = select_device(device or tc["device"])
    batch = batch or tc["batch"]
    epochs = epochs or tc["epochs"]
    weights = resolve("models") / tc["model"]  # pretrained weights are downloaded here (~6 MB)
    weights.parent.mkdir(parents=True, exist_ok=True)
    project = resolve(tc["project"])

    log.info("Device: %s | torch %s | CUDA available: %s", device, torch.__version__, torch.cuda.is_available())
    if device != "cpu":
        props = torch.cuda.get_device_properties(0)
        log.info("GPU: %s (%.1f GB)", props.name, props.total_memory / 1e9)

    while True:
        model = YOLO(str(weights))  # transfer learning: start from COCO-pretrained weights
        args = dict(
            data=str(data_yaml), epochs=epochs, imgsz=tc["imgsz"], batch=batch, device=device,
            workers=tc["workers"], patience=tc["patience"], optimizer=tc["optimizer"], lr0=tc["lr0"],
            cos_lr=tc["cosine_lr"], amp=tc["amp"] and device != "cpu", cache=tc["cache"],
            seed=cfg["seed"], deterministic=True, project=str(project), name=tc["name"],
            # exist_ok=False: every run gets its own folder (name, name2, ...), earlier runs are never overwritten
            exist_ok=False, plots=True, verbose=True, **tc["augment"],
        )
        t0 = time.time()
        try:
            model.train(**args)
            break
        except Exception as err:  # noqa: BLE001 - re-raised unless it is a CUDA OOM
            if device == "cpu" or not _is_oom(err):
                raise
            torch.cuda.empty_cache()
            if batch // 2 >= tc["min_batch"]:
                batch //= 2
                log.warning("CUDA out of memory - retrying with batch=%d", batch)
            else:
                device, batch = "cpu", tc["min_batch"]
                log.warning("CUDA out of memory even at min batch - falling back to CPU (slow).")

    run_dir = Path(model.trainer.save_dir)
    best = run_dir / "weights" / "best.pt"
    if not best.exists():
        raise FileNotFoundError(f"Training finished but no best.pt found in {run_dir / 'weights'}")
    dst = resolve(cfg["inference"]["weights"])
    summary_path = resolve("results/reports/training_summary.json")
    if dst.exists():  # keep the previously deployed model instead of silently overwriting it
        shutil.copy2(dst, dst.with_name(dst.stem + "_previous.pt"))
        if summary_path.exists():
            shutil.copy2(summary_path, summary_path.with_name("training_summary_previous.json"))
        log.info("Previous checkpoint backed up to %s", dst.with_name(dst.stem + "_previous.pt"))
    shutil.copy2(best, dst)

    summary = {
        "model": tc["model"], "epochs_requested": epochs,
        "epochs_completed": int(model.trainer.epoch) + 1, "best_fitness": float(model.trainer.best_fitness or 0),
        "batch": batch, "imgsz": tc["imgsz"], "device": device,
        "gpu": torch.cuda.get_device_name(0) if device != "cpu" else "cpu",
        "train_time_min": round((time.time() - t0) / 60, 1),
        "run_dir": str(run_dir.relative_to(resolve("."))).replace("\\", "/"),
        "hyperparameters": {k: v for k, v in args.items() if k not in ("data", "project")},
    }
    save_json(summary, summary_path)
    log.info("Best checkpoint copied to %s", dst)
    log.info("Run `python run.py evaluate` next: it re-selects the deployed thresholds for this new model.")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--device", help="'auto', 'cpu' or a CUDA index such as 0")
    ap.add_argument("--batch", type=int)
    a = ap.parse_args()
    print(train(a.epochs, a.device, a.batch))
