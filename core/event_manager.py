"""Event manager: runs the detection -> decision -> save -> alert pipeline.

This is the single entry point the UI uses to process an image. It hides the
details of YOLO, classification, database writes and alerts.
"""
from __future__ import annotations

import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from alerts.local_alert import LocalAlertSystem
from database.db import Database, DatabaseError
from detection.image_processing import (
    ImageProcessingError,
    draw_detections,
    load_image,
    save_frame,
)
from utils.config import BASE_DIR, ensure_directories, resolve_path, resolve_sound_name
from .decision_engine import DecisionEngine

if TYPE_CHECKING:
    from detection.object_detection import ObjectDetector

DEFAULT_SOURCE = "Laptop Webcam"


class EventManager:
    """Coordinates detection, decision, persistence and local alerts."""

    def __init__(
        self,
        db: Database | None = None,
        detector: ObjectDetector | None = None,
        alert_system: LocalAlertSystem | None = None,
        decision_engine: DecisionEngine | None = None,
        load_detector: bool = True,
    ) -> None:
        ensure_directories()
        self.db = db or Database()
        if detector is not None:
            self.detector = detector
        elif load_detector:
            from detection.object_detection import get_detector

            self.detector = get_detector(self.db.get_model_path())
        else:
            self.detector = None
        self.alert_system = alert_system or LocalAlertSystem()
        self.decision_engine = decision_engine or DecisionEngine(
            cooldown_seconds=self.db.get_float("cooldown_seconds", 10.0)
        )
        self._inference_count = 0
        self.last_error: str | None = None
        self._model_setting = str(self.db.get_model_path().resolve())

    # ------------------------------------------------------------ settings
    def _apply_settings(self) -> tuple[float, float, dict[str, Any]]:
        threshold = self.db.get_float("confidence_threshold", 0.45)
        cooldown = self.db.get_float("cooldown_seconds", 10.0)
        sound = {
            "enabled": self.db.get_bool("alert_sound", True),
            "name": resolve_sound_name(self.db.get_setting("alert_sound_name")),
            "volume": max(0.0, min(100.0, self.db.get_float("alert_volume", 70.0))),
            "muted": self.db.get_bool("alert_muted", False),
        }
        self.decision_engine.set_cooldown(cooldown)
        return threshold, cooldown, sound

    def refresh_model_path(self) -> None:
        """Reload the detector if the model path setting changed."""
        model_path = str(self.db.get_model_path().resolve())
        if model_path != self._model_setting or self.detector is None:
            from detection.object_detection import get_detector

            self._model_setting = model_path
            self.detector = get_detector(
                model_path, self.db.get_float("confidence_threshold", 0.45)
            )

    # ------------------------------------------------------------ processing
    def process_frame(
        self,
        frame: np.ndarray,
        source: str = DEFAULT_SOURCE,
        save_captured_image: bool = True,
        force_save: bool = False,
        trigger_alert: bool = True,
    ) -> dict[str, Any]:
        """Process one BGR frame and return a structured result dictionary."""
        self.last_error = None
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return self._failure("No valid image frame to process.")

        threshold, _cooldown, sound = self._apply_settings()
        self.refresh_model_path()

        # 1. AI detection
        det_result = self.detector.detect(frame, confidence_threshold=threshold)
        if not det_result.success:
            return self._failure(det_result.error or "AI detection failed.")
        self._inference_count += 1

        # 2. Decision engine
        det_dicts = det_result.to_dicts()
        decision = self.decision_engine.evaluate(det_dicts)
        annotated = draw_detections(frame, det_dicts)

        result: dict[str, Any] = {
            "success": True,
            "error": None,
            "annotated": annotated,
            "original": frame,
            "detections": det_dicts,
            "decision": decision,
            "inference_ms": round(det_result.inference_ms, 1),
            "event_id": None,
            "event": None,
            "image_path": None,
            "image_saved": False,
            "suppressed": bool(decision.get("suppressed")),
            "alert": None,
            "sound_played": False,
        }

        # 3. Save image and record event (unless suppressed or nothing detected)
        if decision.get("should_record"):
            image_rel = None
            should_save = force_save or (
                save_captured_image and self.db.get_bool("auto_capture", True)
            )
            if should_save:
                image_rel = self._save_image(frame, source)
                result["image_path"] = image_rel
                result["image_saved"] = image_rel is not None

            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            event = {
                "timestamp": timestamp,
                "event_type": decision["event_type"],
                "object_class": decision["object_class"],
                "confidence": decision["confidence"],
                "object_count": decision["object_count"],
                "image_path": image_rel or "",
                "source": source,
                "detection_status": decision["detection_status"],
                "human_count": decision["human_count"],
                "animal_count": decision["animal_count"],
                "other_count": decision["other_count"],
            }
            try:
                event["event_id"] = self.db.insert_event(event)
                result["event_id"] = event["event_id"]
                result["event"] = event
            except DatabaseError as exc:
                result["success"] = False
                result["error"] = str(exc)
                self.last_error = str(exc)
                return result

            # 4. Local alert for recorded living-being intrusion events
            if trigger_alert and decision.get("is_intrusion"):
                alert_result = self.alert_system.trigger(
                    decision,
                    sound_enabled=sound["enabled"],
                    timestamp=timestamp,
                    sound_name=sound["name"],
                    volume=sound["volume"],
                    muted=sound["muted"],
                    event_id=event["event_id"],
                )
                result["alert"] = alert_result["alert"]
                result["sound_played"] = alert_result["sound_played"]

        return result

    def process_image_path(
        self,
        image_path: str | Path,
        source: str = "Manual Upload",
        force_save: bool = False,
        trigger_alert: bool = True,
    ) -> dict[str, Any]:
        """Load an image file and process it. Returns failure dict on read errors."""
        try:
            frame = load_image(image_path)
        except ImageProcessingError as exc:
            return self._failure(str(exc))
        return self.process_frame(
            frame, source=source, save_captured_image=True,
            force_save=force_save, trigger_alert=trigger_alert,
        )

    def process_image_bytes(
        self,
        data: bytes,
        source: str = "Manual Upload",
        force_save: bool = True,
        trigger_alert: bool = True,
        filename: str = "upload",
    ) -> dict[str, Any]:
        """Decode uploaded image bytes and process the image."""
        from detection.image_processing import load_image_from_bytes

        try:
            frame = load_image_from_bytes(data)
        except ImageProcessingError as exc:
            return self._failure(str(exc))
        return self.process_frame(
            frame, source=source, save_captured_image=True,
            force_save=force_save, trigger_alert=trigger_alert,
        )

    def process_external_detections(
        self,
        frame: np.ndarray,
        detections: list[dict[str, Any]],
        *,
        source: str = "Google Colab Cloud AI",
        inference_ms: float = 0.0,
        cloud_count: int | None = None,
        source_width: int | None = None,
        source_height: int | None = None,
        save_captured_image: bool = True,
        force_save: bool = True,
        trigger_alert: bool = True,
        play_server_sound: bool = True,
    ) -> dict[str, Any]:
        """Run decision, image save, DB insert and alert steps for external detections.

        Used by cloud inference modes (e.g. Google Colab Flask API) so the app
        reuses the exact existing persistence and alert pipeline without running
        local PyTorch / YOLO inference.
        """
        self.last_error = None
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return self._failure("No valid image frame to process.")

        _threshold, _cooldown, sound = self._apply_settings()
        det_dicts = list(detections or [])
        decision = self.decision_engine.evaluate(det_dicts)
        annotated = draw_detections(
            frame,
            det_dicts,
            source_width=source_width,
            source_height=source_height,
        )
        has_bboxes = any(bool(d.get("bbox")) for d in det_dicts if isinstance(d, dict))

        result: dict[str, Any] = {
            "success": True,
            "error": None,
            "annotated": annotated,
            "original": frame,
            "detections": det_dicts,
            "decision": decision,
            "inference_ms": round(float(inference_ms), 1),
            "event_id": None,
            "event": None,
            "image_path": None,
            "image_saved": False,
            "suppressed": bool(decision.get("suppressed")),
            "alert": None,
            "sound_played": False,
            "via_colab": True,
            "cloud_count": int(cloud_count) if cloud_count is not None else len(det_dicts),
            "image_width": source_width,
            "image_height": source_height,
            "has_bboxes": has_bboxes,
        }

        if decision.get("should_record"):
            image_rel = None
            should_save = force_save or (
                save_captured_image and self.db.get_bool("auto_capture", True)
            )
            if should_save:
                image_rel = self._save_image(frame, source)
                result["image_path"] = image_rel
                result["image_saved"] = image_rel is not None

            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            event = {
                "timestamp": timestamp,
                "event_type": decision["event_type"],
                "object_class": decision["object_class"],
                "confidence": decision["confidence"],
                "object_count": decision["object_count"],
                "image_path": image_rel or "",
                "source": source,
                "detection_status": decision["detection_status"],
                "human_count": decision["human_count"],
                "animal_count": decision["animal_count"],
                "other_count": decision["other_count"],
            }
            try:
                event["event_id"] = self.db.insert_event(event)
                result["event_id"] = event["event_id"]
                result["event"] = event
            except DatabaseError as exc:
                result["success"] = False
                result["error"] = str(exc)
                self.last_error = str(exc)
                return result

            if trigger_alert and decision.get("is_intrusion"):
                alert_result = self.alert_system.trigger(
                    decision,
                    sound_enabled=(sound["enabled"] and play_server_sound),
                    timestamp=timestamp,
                    sound_name=sound["name"],
                    volume=sound["volume"],
                    muted=sound["muted"],
                    event_id=event["event_id"],
                )
                result["alert"] = alert_result["alert"]
                result["sound_played"] = alert_result["sound_played"]

        return result

    # --------------------------------------------------------------- helpers
    def _save_image(self, frame: np.ndarray, source: str) -> str | None:
        """Save the frame in the configured folder. Return a project-relative path."""
        try:
            directory = self.db.get_image_dir()
            if not str(self.db.get_setting("image_storage_dir") or "").strip():
                directory = resolve_path("captured_images")
            directory.mkdir(parents=True, exist_ok=True)
            prefix = "upload" if "upload" in source.lower() else "capture"
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            filename = f"{prefix}_{stamp}_{uuid.uuid4().hex[:6]}.jpg"
            saved = save_frame(frame, directory / filename)
            return self._to_project_path(saved)
        except (ImageProcessingError, OSError) as exc:
            self.last_error = f"Image could not be saved: {exc}"
            return None

    @staticmethod
    def _to_project_path(path: Path) -> str:
        try:
            return path.resolve().relative_to(BASE_DIR.resolve()).as_posix()
        except ValueError:
            return str(path.resolve())

    def _failure(self, message: str) -> dict[str, Any]:
        self.last_error = message
        return {
            "success": False,
            "error": message,
            "annotated": None,
            "original": None,
            "detections": [],
            "decision": None,
            "inference_ms": 0.0,
            "event_id": None,
            "event": None,
            "image_path": None,
            "image_saved": False,
            "suppressed": False,
            "alert": None,
            "sound_played": False,
        }

    def status(self) -> dict[str, Any]:
        model_status = (
            self.detector.status()
            if self.detector is not None
            else {
                "loaded": False,
                "model_name": "cloud-only",
                "model_path": str(self.db.get_model_path()),
                "model_exists": self.db.get_model_path().exists(),
                "confidence_threshold": self.db.get_float("confidence_threshold", 0.45),
                "error": None,
            }
        )
        return {
            "db_path": str(self.db.db_path),
            "model": model_status,
            "cooldown_seconds": self.decision_engine.cooldown_seconds,
            "cooldown_remaining": round(self.decision_engine.cooldown_remaining(), 1),
            "inference_count": self._inference_count,
        }
