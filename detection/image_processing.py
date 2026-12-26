"""OpenCV image helpers: loading, validation, drawing boxes, motion detection."""
from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .classification import CATEGORY_COLORS_BGR, CATEGORY_HUMAN, CATEGORY_OTHER, classify_label


class ImageProcessingError(RuntimeError):
    """Raised when an image cannot be read or processed."""


def validate_frame(frame: Any) -> bool:
    """Return True if the object is a usable non-empty image array."""
    return isinstance(frame, np.ndarray) and frame.size > 0 and frame.ndim in (2, 3)


def load_image(path: str | Path) -> np.ndarray:
    """Read an image file as BGR. Raises ImageProcessingError on failure."""
    p = Path(path)
    if not p.exists():
        raise ImageProcessingError(f"Image file not found: {p}")
    try:
        data = np.fromfile(str(p), dtype=np.uint8)  # supports non-ASCII paths
        frame = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    except (OSError, cv2.error) as exc:
        raise ImageProcessingError(f"Could not read image {p.name}: {exc}") from exc
    if frame is None or frame.size == 0:
        raise ImageProcessingError(f"Invalid or unsupported image file: {p.name}")
    return frame


def load_image_from_bytes(data: bytes) -> np.ndarray:
    """Decode uploaded image bytes as BGR. Raises ImageProcessingError."""
    if not data:
        raise ImageProcessingError("Uploaded file is empty.")
    try:
        arr = np.frombuffer(data, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except (ValueError, cv2.error) as exc:
        raise ImageProcessingError(f"Invalid image data: {exc}") from exc
    if frame is None or frame.size == 0:
        raise ImageProcessingError("Invalid image. Use a JPG, PNG, BMP or WebP file.")
    return frame


def bgr_to_rgb(frame: np.ndarray) -> np.ndarray:
    """Convert an OpenCV BGR frame to RGB for Streamlit display."""
    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
    if frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2RGB)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def encode_jpeg(frame: np.ndarray, quality: int = 88) -> bytes:
    """Encode a BGR frame as JPEG bytes (for st.image)."""
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise ImageProcessingError("Could not encode image as JPEG.")
    return buf.tobytes()


def save_frame(frame: np.ndarray, path: str | Path) -> Path:
    """Save a BGR frame to a file. Raises ImageProcessingError on failure."""
    if not validate_frame(frame):
        raise ImageProcessingError("Cannot save an empty image.")
    p = Path(path)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        ok, buf = cv2.imencode(p.suffix or ".jpg", frame)
        if not ok:
            raise ImageProcessingError("Image encoding failed.")
        buf.tofile(str(p))  # supports non-ASCII paths on Windows
        return p
    except OSError as exc:
        raise ImageProcessingError(f"Could not save image: {exc}") from exc


def _extract_bbox_coords(bbox: Any) -> tuple[float, float, float, float] | None:
    """Extract (x1, y1, x2, y2) from either a dict or a 4-element sequence."""
    if isinstance(bbox, dict):
        if not all(k in bbox for k in ("x1", "y1", "x2", "y2")):
            return None
        vals = (bbox["x1"], bbox["y1"], bbox["x2"], bbox["y2"])
    elif isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        vals = bbox
    else:
        return None
    try:
        x1, y1, x2, y2 = [float(v) for v in vals]
    except (TypeError, ValueError):
        return None
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def _positive_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if num > 0 else None


def draw_detections(
    frame: np.ndarray,
    detections: list[dict[str, Any]],
    source_width: int | float | None = None,
    source_height: int | float | None = None,
) -> np.ndarray:
    """Return a copy of the frame with bounding boxes, class labels and confidence.

    Supports both ``[x1, y1, x2, y2]`` sequences and ``{x1, y1, x2, y2}`` dicts.
    Automatically scales coordinates when ``source_width``/``source_height`` (or
    per-detection ``image_width``/``image_height``) differ from ``frame`` size.
    """
    if not validate_frame(frame):
        return frame
    canvas = frame.copy()
    height, width = canvas.shape[:2]
    thickness = max(2, int(round(min(height, width) / 320)))
    font_scale = max(0.45, min(height, width) / 1100.0)
    default_src_w = _positive_float(source_width)
    default_src_h = _positive_float(source_height)

    for det in detections or []:
        if not isinstance(det, dict):
            continue
        coords = _extract_bbox_coords(det.get("bbox"))
        if coords is None:
            continue
        x1, y1, x2, y2 = coords

        src_w = _positive_float(det.get("image_width")) or default_src_w
        src_h = _positive_float(det.get("image_height")) or default_src_h
        if src_w and src_h and (int(round(src_w)) != width or int(round(src_h)) != height):
            scale_x = width / src_w
            scale_y = height / src_h
            x1, x2 = x1 * scale_x, x2 * scale_x
            y1, y2 = y1 * scale_y, y2 * scale_y

        ix1 = max(0, min(width - 1, int(round(x1))))
        iy1 = max(0, min(height - 1, int(round(y1))))
        ix2 = max(0, min(width - 1, int(round(x2))))
        iy2 = max(0, min(height - 1, int(round(y2))))
        if ix2 <= ix1 or iy2 <= iy1:
            continue

        raw_name = str(det.get("class_name") or det.get("animal") or "object").strip()
        category = det.get("category") or classify_label(raw_name)
        color = CATEGORY_COLORS_BGR.get(category, CATEGORY_COLORS_BGR[CATEGORY_OTHER])
        cv2.rectangle(canvas, (ix1, iy1), (ix2, iy2), color, thickness)

        if category == CATEGORY_HUMAN:
            display_name = "Person"
            text_color = (255, 255, 255)
        else:
            display_name = raw_name.replace("_", " ").title()
            text_color = (20, 20, 20)

        try:
            conf = float(det.get("confidence", 0.0))
        except (TypeError, ValueError):
            conf = 0.0
        conf = max(0.0, min(1.0, conf))
        label = f"{display_name} {conf * 100:.0f}%"

        (tw, th), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
        )
        pad_x = 4
        box_h = th + baseline + 6
        label_top = max(0, iy1 - box_h)
        label_bottom = label_top + box_h
        label_right = min(width - 1, ix1 + tw + pad_x * 2)
        cv2.rectangle(
            canvas, (ix1, label_top), (label_right, label_bottom), color, -1
        )
        text_y = min(height - 1, label_bottom - baseline - 3)
        cv2.putText(
            canvas, label, (ix1 + pad_x, text_y), cv2.FONT_HERSHEY_SIMPLEX,
            font_scale, text_color, max(1, thickness - 1), cv2.LINE_AA,
        )
    return canvas


class MotionDetector:
    """Optional webcam motion detector using OpenCV background subtraction."""

    def __init__(self, min_area_ratio: float = 0.006, threshold: int = 25) -> None:
        self.min_area_ratio = min_area_ratio
        self.threshold = threshold
        self._bg = cv2.createBackgroundSubtractorMOG2(
            history=300, varThreshold=threshold, detectShadows=False
        )
        self._kernel = np.ones((5, 5), np.uint8)

    def detect(self, frame: np.ndarray) -> bool:
        """Return True if enough moving pixels are found in this frame."""
        if not validate_frame(frame):
            return False
        try:
            small = cv2.resize(frame, (320, 240))
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (5, 5), 0)
            mask = self._bg.apply(gray)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel)
            mask = cv2.dilate(mask, self._kernel, iterations=2)
            changed = cv2.countNonZero(mask)
            return (changed / float(mask.size)) > self.min_area_ratio
        except cv2.error:
            return False

    def reset(self) -> None:
        self._bg = cv2.createBackgroundSubtractorMOG2(
            history=300, varThreshold=self.threshold, detectShadows=False
        )


def frame_to_uploaded_bytes(image_bytes: bytes, filename: str = "upload.jpg") -> io.BytesIO:
    """Small helper for tests: wrap bytes in a file-like object."""
    buffer = io.BytesIO(image_bytes)
    buffer.name = filename
    return buffer
