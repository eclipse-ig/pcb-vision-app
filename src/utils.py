"""Shared helpers: project paths, config loading, seeding, device selection, logging."""
from __future__ import annotations

import json
import logging
import random
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


def get_logger(name: str = "pcb_vision") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s", "%H:%M:%S"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


@lru_cache(maxsize=1)
def load_config(path: str | None = None) -> dict[str, Any]:
    cfg_path = Path(path) if path else CONFIG_PATH
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve(rel: str | Path) -> Path:
    """Resolve a config path relative to the project root (absolute paths pass through)."""
    p = Path(rel)
    return p if p.is_absolute() else PROJECT_ROOT / p


def class_names(cfg: dict | None = None) -> list[str]:
    cfg = cfg or load_config()
    return [c["name"] for c in cfg["classes"]]


def display_names(cfg: dict | None = None) -> dict[str, str]:
    cfg = cfg or load_config()
    return {c["name"]: c["display"] for c in cfg["classes"]}


def deeppcb_id_to_index(cfg: dict | None = None) -> dict[int, int]:
    """Map DeepPCB type IDs (1..6) to contiguous YOLO indices (0..5)."""
    cfg = cfg or load_config()
    return {c["id"]: i for i, c in enumerate(cfg["classes"])}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def select_device(pref: str | int = "auto") -> str:
    """Return '0' (first CUDA GPU) or 'cpu'."""
    import torch

    if str(pref).lower() == "cpu":
        return "cpu"
    # is_available() can be True while no device is visible (e.g. CUDA_VISIBLE_DEVICES=""), so check both
    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        return "0" if str(pref).lower() == "auto" else str(pref)
    if str(pref).lower() not in ("auto", "cpu"):
        get_logger().warning("CUDA requested (%s) but not available - falling back to CPU.", pref)
    return "cpu"


SELECTED_THRESHOLDS = "results/reports/selected_threshold.json"
FALLBACK_CONF, FALLBACK_MIN_DIFF = 0.25, 0.01


def inference_thresholds(cfg: dict | None = None) -> tuple[float, float]:
    """Deployed (confidence, template_min_diff).

    A config value of 'auto' means "use the value selected on the validation split by evaluate.py"
    (results/reports/selected_threshold.json), so retraining/re-evaluating can never leave the app
    with stale hand-copied thresholds. A number in the config overrides it.
    """
    cfg = cfg or load_config()
    ic = cfg["inference"]
    sel_path = resolve(SELECTED_THRESHOLDS)
    sel = load_json(sel_path) if sel_path.exists() else {}

    def pick(key: str, sel_key: str, fallback: float) -> float:
        val = ic.get(key, "auto")
        if str(val).lower() != "auto":
            return float(val)
        if sel_key in sel:
            return float(sel[sel_key])
        get_logger().warning("%s=auto but %s has no '%s' (run `python run.py evaluate`); using %.2f.",
                             key, sel_path.name, sel_key, fallback)
        return fallback

    conf = pick("conf", "conf", FALLBACK_CONF)
    min_diff = pick("template_min_diff", "template_min_diff", FALLBACK_MIN_DIFF)
    if not 0.0 < conf < 1.0 or not 0.0 <= min_diff < 1.0:
        raise ValueError(f"Invalid inference thresholds: conf={conf}, template_min_diff={min_diff}")
    return conf, min_diff


def write_data_yaml(cfg: dict | None = None) -> Path:
    """(Re)write dataset/data.yaml pointing at the processed dataset in the CURRENT project location.

    Ultralytics needs an absolute 'path'; regenerating it before every train/evaluate keeps the project
    portable (moving or copying the folder to another PC no longer breaks training).
    """
    cfg = cfg or load_config()
    out = resolve(cfg["dataset"]["processed_dir"])
    if not (out / "images" / "train").exists():
        raise FileNotFoundError(f"Processed dataset not found at {out}. Build it with:  python run.py prepare")
    names = class_names(cfg)
    content = {
        "path": str(out.resolve()).replace("\\", "/"),
        "train": "images/train", "val": "images/val", "test": "images/test",
        "nc": len(names), "names": dict(enumerate(names)),
    }
    data_yaml = resolve(cfg["dataset"]["data_yaml"])
    data_yaml.parent.mkdir(parents=True, exist_ok=True)
    with open(data_yaml, "w", encoding="utf-8") as f:
        f.write("# Auto-generated (src/utils.py:write_data_yaml) - DeepPCB in YOLO format. Do not edit.\n")
        yaml.safe_dump(content, f, sort_keys=False)
    return data_yaml


def save_json(obj: Any, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    return path


def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
