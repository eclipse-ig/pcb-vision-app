"""Image loading, validation and preprocessing for inference.

Training-time augmentation is done by Ultralytics (configured in config.yaml -> train.augment);
this module handles robust loading of *user-supplied* images for the inference pipeline.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MIN_SIDE = 64          # smaller images cannot contain a meaningful PCB tile
MAX_SIDE = 8000        # protect memory on a 16 GB laptop
NATIVE_SIZE = 640      # DeepPCB tile size the model was trained on

# BGR colours, one per class index (colour-blind-friendly-ish, high contrast on black/white PCBs)
CLASS_COLORS = [
    (40, 40, 230),    # open            - red
    (230, 120, 20),   # short           - blue
    (20, 170, 20),    # mousebite       - green
    (0, 170, 255),    # spur            - orange
    (200, 40, 200),   # spurious copper - magenta
    (200, 200, 0),    # pin hole        - cyan
]


class ImageValidationError(ValueError):
    """Raised when an uploaded file is not a usable PCB image."""


def check_extension(filename: str) -> None:
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ImageValidationError(
            f"'{filename}': unsupported format '{ext or 'none'}'. Allowed: JPG, JPEG, PNG.")


def decode_image(data: bytes, filename: str = "image") -> np.ndarray:
    """Decode raw bytes into a 3-channel BGR uint8 image, raising clear errors on failure."""
    check_extension(filename)
    if not data:
        raise ImageValidationError(f"'{filename}' is empty (0 bytes).")
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ImageValidationError(f"'{filename}' could not be decoded - the file is corrupted or not an image.")
    return to_bgr(img, filename)


def load_image(path: str | Path) -> np.ndarray:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")
    return decode_image(path.read_bytes(), path.name)


def to_bgr(img: np.ndarray, filename: str = "image") -> np.ndarray:
    """Normalise channel layout / dtype: greyscale, BGRA and 16-bit inputs become 8-bit BGR."""
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.ndim == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    elif img.ndim != 3 or img.shape[2] != 3:
        raise ImageValidationError(f"'{filename}': unsupported image shape {img.shape}.")
    h, w = img.shape[:2]
    if min(h, w) < MIN_SIDE:
        raise ImageValidationError(f"'{filename}' is too small ({w}x{h}); minimum side is {MIN_SIDE}px.")
    if max(h, w) > MAX_SIDE:
        raise ImageValidationError(f"'{filename}' is too large ({w}x{h}); maximum side is {MAX_SIDE}px.")
    return img


def dimension_warning(img: np.ndarray) -> str | None:
    """Return a user-facing note if the image differs from the training distribution."""
    h, w = img.shape[:2]
    if (h, w) != (NATIVE_SIZE, NATIVE_SIZE):
        return (f"Image is {w}x{h}. The model was trained on {NATIVE_SIZE}x{NATIVE_SIZE} DeepPCB tiles "
                f"(~48 px/mm). It will be letterboxed to {NATIVE_SIZE}px; accuracy may drop if the "
                f"scale differs strongly from the training data.")
    return None


def binarize(img: np.ndarray) -> np.ndarray:
    """Otsu binarisation, mirroring DeepPCB's own preprocessing (thresholded CCD scans).

    Useful for non-binarised greyscale/colour PCB photos so they resemble the training domain.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR)


def encode_png(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("Failed to encode image as PNG.")
    return buf.tobytes()


def bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
