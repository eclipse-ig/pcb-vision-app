"""ResNet18 defect-PATCH classifier (comparison experiment).

IMPORTANT: this is image *classification*, not object detection. It is given a patch that is
already cropped around a ground-truth box and only answers "which defect type is this?" (or
"defect-free"). YOLO, by contrast, must both *find* (localise) and classify every defect in a
full 640x640 image. The two are therefore not directly comparable; see the README.

Patches:
  * defect patches: each ground-truth box, enlarged by `context`, cropped from the tested image.
  * defect-free patches (class 'no_defect'): the SAME window cropped from the aligned
    defect-free template image -> hard negatives with identical circuit context.
Patches follow the YOLO split (train/val/test via dataset/processed/manifest.csv): no leakage.

Usage:  python src/resnet_classifier.py
"""
from __future__ import annotations

import argparse
import csv
import time

import cv2
import numpy as np

from utils import class_names, display_names, get_logger, load_config, resolve, save_json, set_seed

log = get_logger("resnet")
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


def crop_patch(img: np.ndarray, box, context: float, size: int) -> np.ndarray:
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(x2 - x1, y2 - y1) * context  # square crop keeps the aspect ratio
    h, w = img.shape[:2]
    a, b = int(round(cx - side / 2)), int(round(cy - side / 2))
    c, d = int(round(cx + side / 2)), int(round(cy + side / 2))
    pad = max(0, -a, -b, c - w, d - h)
    if pad:
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        a, b, c, d = a + pad, b + pad, c + pad, d + pad
    return cv2.resize(img[b:d, a:c], (size, size), interpolation=cv2.INTER_AREA)


def build_patches(cfg: dict) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    rc = cfg["resnet"]
    raw = resolve(cfg["dataset"]["raw_dir"])
    proc = resolve(cfg["dataset"]["processed_dir"])
    manifest_path = proc / "manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(f"{manifest_path} missing. Run python src/dataset_converter.py first.")
    nc = len(cfg["classes"])
    data: dict[str, tuple[list, list]] = {"train": ([], []), "val": ([], []), "test": ([], [])}
    with open(manifest_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            X, Y = data[row["split"]]
            test = cv2.imread(str(raw / row["test_image"]), cv2.IMREAD_GRAYSCALE)
            temp = cv2.imread(str(raw / row["template_image"]), cv2.IMREAD_GRAYSCALE)
            if test is None:
                raise IOError(f"Cannot read {row['test_image']}")
            lbl = proc / "labels" / row["split"] / f"{row['stem']}.txt"
            for line in lbl.read_text().splitlines():
                c, xc, yc, w, h = map(float, line.split())
                box = ((xc - w / 2) * 640, (yc - h / 2) * 640, (xc + w / 2) * 640, (yc + h / 2) * 640)
                X.append(crop_patch(test, box, rc["context"], rc["patch_size"]))
                Y.append(int(c))
                if rc["include_defect_free"] and temp is not None:
                    X.append(crop_patch(temp, box, rc["context"], rc["patch_size"]))
                    Y.append(nc)  # 'no_defect'
    return {s: (np.stack(X), np.array(Y)) for s, (X, Y) in data.items()}


class PatchDataset:
    def __init__(self, X, Y, train: bool):
        self.X, self.Y, self.train = X, Y, train

    def __len__(self):
        return len(self.Y)

    def __getitem__(self, i):
        import torch

        x = self.X[i]
        if self.train:  # augmentation: flips, 90-degree rotations, small shifts
            if np.random.rand() < 0.5:
                x = x[:, ::-1]
            if np.random.rand() < 0.5:
                x = x[::-1, :]
            x = np.rot90(x, np.random.randint(4))
            dx, dy = np.random.randint(-6, 7, 2)
            x = np.roll(x, (dy, dx), axis=(0, 1))
        x = np.repeat((x.astype(np.float32) / 255.0)[..., None], 3, axis=2)
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))), int(self.Y[i])


def build_model(n_classes: int, pretrained: bool = True):
    import torch.nn as nn
    from torchvision.models import ResNet18_Weights, resnet18

    m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    m.fc = nn.Linear(m.fc.in_features, n_classes)  # transfer learning: replace the ImageNet head
    return m


def run_epoch(model, loader, device, criterion, optimizer=None, scaler=None):
    import torch

    train = optimizer is not None
    model.train(train)
    tot_loss, preds, gts = 0.0, [], []
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                out = model(x)
                loss = criterion(out, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            tot_loss += loss.item() * len(y)
            preds.append(out.argmax(1).cpu().numpy())
            gts.append(y.cpu().numpy())
    preds, gts = np.concatenate(preds), np.concatenate(gts)
    return tot_loss / len(gts), float((preds == gts).mean()), preds, gts


def main(epochs: int | None = None) -> dict:
    import torch
    from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
    from torch.utils.data import DataLoader

    cfg = load_config()
    rc = cfg["resnet"]
    set_seed(cfg["seed"])
    epochs = epochs or rc["epochs"]
    labels = [display_names()[n] for n in class_names()] + (["No defect"] if rc["include_defect_free"] else [])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t0 = time.time()
    data = build_patches(cfg)
    log.info("Patches: %s (built in %.0fs)", {s: len(v[1]) for s, v in data.items()}, time.time() - t0)
    loaders = {s: DataLoader(PatchDataset(*data[s], train=s == "train"), batch_size=rc["batch"],
                             shuffle=s == "train", num_workers=0, pin_memory=device.type == "cuda")
               for s in data}

    model = build_model(len(labels)).to(device)
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=rc["lr"], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    out_path = resolve(rc["weights_out"])
    out_path.parent.mkdir(parents=True, exist_ok=True)

    history, best_acc = [], -1.0
    for ep in range(1, epochs + 1):
        tl, ta, _, _ = run_epoch(model, loaders["train"], device, criterion, optimizer, scaler)
        vl, va, _, _ = run_epoch(model, loaders["val"], device, criterion)
        scheduler.step()
        history.append({"epoch": ep, "train_loss": tl, "train_acc": ta, "val_loss": vl, "val_acc": va})
        log.info("epoch %d/%d  train loss %.4f acc %.4f | val loss %.4f acc %.4f", ep, epochs, tl, ta, vl, va)
        if va > best_acc:  # model selection on VALIDATION only
            best_acc = va
            torch.save({"state_dict": model.state_dict(), "labels": labels, "arch": "resnet18",
                        "patch_size": rc["patch_size"], "context": rc["context"], "epoch": ep}, out_path)

    ckpt = torch.load(out_path, map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    _, test_acc, preds, gts = run_epoch(model, loaders["test"], device, criterion)
    p, r, f1, sup = precision_recall_fscore_support(gts, preds, labels=range(len(labels)), zero_division=0)
    cm = confusion_matrix(gts, preds, labels=range(len(labels)))
    mp, mr, mf, _ = precision_recall_fscore_support(gts, preds, average="macro", zero_division=0)
    result = {
        "task": "patch classification (ground-truth boxes given) - NOT detection",
        "arch": "resnet18 (ImageNet-pretrained)", "classes": labels, "best_epoch": ckpt["epoch"],
        "n_patches": {s: int(len(v[1])) for s, v in data.items()},
        "test_accuracy": test_acc, "macro_precision": float(mp), "macro_recall": float(mr), "macro_f1": float(mf),
        "per_class": {l: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f1[i]), "support": int(sup[i])}
                      for i, l in enumerate(labels)},
        "confusion_matrix": cm.tolist(), "history": history,
        "train_time_min": round((time.time() - t0) / 60, 1), "device": str(device),
    }
    save_json(result, resolve("results/reports/resnet_metrics.json"))
    print(classification_report(gts, preds, target_names=labels, digits=4, zero_division=0))
    plot(result, labels)
    return result


def plot(result: dict, labels: list[str]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    g = resolve("results/graphs")
    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(np.array(result["confusion_matrix"]), annot=True, fmt="d", cmap="Greens",
                xticklabels=labels, yticklabels=labels, ax=ax, cbar=False)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"ResNet18 patch classifier - test confusion matrix (acc {result['test_accuracy']:.3f})")
    fig.tight_layout()
    fig.savefig(g / "resnet_confusion_matrix.png", dpi=130)
    plt.close(fig)

    h = result["history"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ep = [x["epoch"] for x in h]
    axes[0].plot(ep, [x["train_loss"] for x in h], label="train")
    axes[0].plot(ep, [x["val_loss"] for x in h], label="validation", ls="--")
    axes[0].set_title("Cross-entropy loss")
    axes[1].plot(ep, [x["train_acc"] for x in h], label="train")
    axes[1].plot(ep, [x["val_acc"] for x in h], label="validation", ls="--")
    axes[1].set_title("Accuracy")
    for a in axes:
        a.set_xlabel("epoch")
        a.grid(alpha=0.3)
        a.legend()
    fig.suptitle("ResNet18 patch classifier training")
    fig.tight_layout()
    fig.savefig(g / "resnet_training_curves.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int)
    a = ap.parse_args()
    r = main(a.epochs)
    print({k: r[k] for k in ("test_accuracy", "macro_precision", "macro_recall", "macro_f1")})
