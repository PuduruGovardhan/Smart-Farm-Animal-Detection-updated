"""Detection package: image processing, classification and YOLO object detection."""
from __future__ import annotations

from .classification import (
    ANIMAL_CLASSES,
    CATEGORY_ANIMAL,
    CATEGORY_HUMAN,
    CATEGORY_OTHER,
    HUMAN_CLASSES,
    classify_detections,
    classify_label,
    register_animal_class,
)
from .image_processing import (
    ImageProcessingError,
    MotionDetector,
    bgr_to_rgb,
    draw_detections,
    load_image,
    load_image_from_bytes,
    save_frame,
    validate_frame,
)

# Lazily exported so cloud AI mode never imports object_detection / ultralytics / torch.
_LAZY_OBJECT_DETECTION = {
    "Detection",
    "DetectionError",
    "DetectionResult",
    "ModelNotFoundError",
    "ObjectDetector",
    "clear_detector_cache",
    "ensure_model",
    "get_detector",
}


def __getattr__(name: str):
    if name in _LAZY_OBJECT_DETECTION:
        from . import object_detection

        return getattr(object_detection, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "ANIMAL_CLASSES",
    "CATEGORY_ANIMAL",
    "CATEGORY_HUMAN",
    "CATEGORY_OTHER",
    "HUMAN_CLASSES",
    "classify_detections",
    "classify_label",
    "register_animal_class",
    "ImageProcessingError",
    "MotionDetector",
    "bgr_to_rgb",
    "draw_detections",
    "load_image",
    "load_image_from_bytes",
    "save_frame",
    "validate_frame",
    "Detection",
    "DetectionError",
    "DetectionResult",
    "ModelNotFoundError",
    "ObjectDetector",
    "clear_detector_cache",
    "ensure_model",
    "get_detector",
]
