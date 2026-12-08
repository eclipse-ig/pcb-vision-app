"""Shared, cached resources for the Streamlit pages."""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from inference import ModelNotFoundError, PCBDetector  # noqa: E402
from inspection import DISCLAIMER  # noqa: E402
from utils import inference_thresholds, load_config, load_json, resolve  # noqa: E402

CFG = load_config()
ASSETS = ROOT / "frontend" / "assets"

# Display name, asset file stem and a one-line explanation for each defect type.
DEFECT_TYPES = [
    ("Open circuit", "open", "A copper track is broken, so the connection is lost."),
    ("Short circuit", "short", "Two tracks that should be separate are joined."),
    ("Mouse bite", "mousebite", "A small bite is missing from the edge of a track."),
    ("Spur", "spur", "A thin spike of copper sticks out of a track."),
    ("Spurious copper", "spurious_copper", "A stray piece of copper where none should be."),
    ("Pin hole", "pin_hole", "A tiny hole inside a copper area."),
]


def page_header(title: str, icon: str, caption: str | None = None) -> None:
    """Consistent page title (with a Material icon) and one-line description."""
    st.title(title, icon=icon, anchor=False)
    if caption:
        st.caption(caption)


def footer() -> None:
    st.space("medium")
    st.caption(DISCLAIMER)


def pct(x: float, digits: int = 1) -> str:
    return f"{x * 100:.{digits}f}%"


def default_conf() -> float:
    """Deployed confidence threshold (validation-selected unless overridden), snapped to the 0.05 slider grid."""
    try:
        conf, _ = inference_thresholds(CFG)
    except ValueError as e:
        st.error(f"Invalid threshold in config.yaml: {e}", icon=":material/error:")
        st.stop()
    return min(0.95, max(0.05, round(conf / 0.05) * 0.05))


@st.cache_resource(show_spinner="Loading YOLOv8 model...")
def get_detector() -> PCBDetector:
    return PCBDetector()


def detector_or_stop() -> PCBDetector:
    """Return the detector or show a clear, actionable error and stop the page."""
    try:
        return get_detector()
    except ModelNotFoundError as e:
        st.error(str(e), icon=":material/error:")
        st.code("python run.py train", language="bash")
        st.stop()
    except Exception as e:  # noqa: BLE001 - surface any loading failure to the user
        st.error(f"Could not load the model: {e}", icon=":material/error:")
        st.stop()


@st.cache_data(ttl=300)
def read_json(rel_path: str) -> dict | None:
    p = resolve(rel_path)
    return load_json(p) if p.exists() else None


def graph(name: str) -> Path | None:
    p = resolve("results/graphs") / name
    return p if p.exists() else None


def sample_images(n: int = 11) -> list[Path]:
    """A few held-out TEST images (never used for training), one per PCB design group, for demos."""
    d = resolve(CFG["dataset"]["processed_dir"]) / "images" / "test"
    if not d.exists():
        return []
    by_group: dict[str, Path] = {}
    for p in sorted(d.glob("*.jpg")):
        by_group.setdefault(p.stem[:5], p)
    return list(by_group.values())[:n]


@st.cache_data(ttl=600)
def _template_index() -> dict[str, str]:
    import csv

    raw = resolve(CFG["dataset"]["raw_dir"])
    manifest = resolve(CFG["dataset"]["processed_dir"]) / "manifest.csv"
    if not manifest.exists():
        return {}
    with open(manifest, encoding="utf-8") as f:
        return {r["stem"]: str(raw / r["template_image"]) for r in csv.DictReader(f)}


def template_for(stem: str) -> Path | None:
    """Aligned defect-free DeepPCB template for a dataset image (None for user uploads)."""
    p = _template_index().get(stem)
    return Path(p) if p and Path(p).exists() else None
