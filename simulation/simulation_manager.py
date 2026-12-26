"""Simulation manager: joins the simulated PIR, laptop camera and pipeline.

It is the high-level controller for the Hardware Simulation and Live Monitoring
pages. Simulated hardware is clearly marked as SIMULATION MODE; nothing here
claims that a physical sensor or ESP32 is connected.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from core.event_manager import EventManager
from database.db import Database
from detection.image_processing import MotionDetector
from hardware.esp32_controller import ESP32Controller
from hardware.simulated_camera import SimulatedCamera
from hardware.simulated_pir import SimulatedPIR
from utils.config import ensure_directories


class SimulationManager:
    """Controls simulated monitoring: PIR -> webcam capture -> AI pipeline."""

    def __init__(
        self,
        db: Database | None = None,
        event_manager: EventManager | None = None,
    ) -> None:
        ensure_directories()
        self.db = db or Database()
        self.event_manager = event_manager or EventManager(db=self.db)
        self.pir = SimulatedPIR()
        self.camera: SimulatedCamera | None = None
        self.esp32 = ESP32Controller()  # placeholder for future hardware
        self._monitoring = False
        self._motion_detector = MotionDetector()

    # ---------------------------------------------------------------- camera
    def _ensure_camera(self) -> SimulatedCamera:
        index = self.db.get_int("camera_index", 0)
        if self.camera is None or self.camera.device_index != index:
            if self.camera is not None:
                self.camera.stop()
            self.camera = SimulatedCamera(index)
        return self.camera

    def connect_camera(self) -> tuple[bool, str]:
        """Connect the laptop webcam. Returns (ok, message)."""
        camera = self._ensure_camera()
        if camera.connect():
            return True, f"Camera {camera.device_index} connected."
        return False, camera.status().get("error") or "Camera connection failed."

    def disconnect_camera(self) -> None:
        if self.camera is not None:
            self.camera.stop()

    def camera_connected(self) -> bool:
        return self.camera is not None and self.camera.is_connected()

    def get_frame(self) -> np.ndarray | None:
        """Return one frame from the connected webcam, or None."""
        if self.camera is None:
            return None
        return self.camera.capture_frame()

    # ------------------------------------------------------------ monitoring
    def start_monitoring(self) -> tuple[bool, str]:
        """Connect the webcam and start the simulated PIR sensor."""
        ok, message = self.connect_camera()
        if not ok:
            return False, message
        self.pir.start()
        self._monitoring = True
        self._motion_detector.reset()
        return True, "Simulated PIR monitoring started."

    def stop_monitoring(self) -> None:
        """Stop the PIR and release the webcam."""
        self._monitoring = False
        self.pir.stop()
        self.disconnect_camera()

    def is_monitoring(self) -> bool:
        return self._monitoring and self.pir.is_active()

    def simulate_no_motion(self) -> None:
        self.pir.simulate_no_motion()

    # ---------------------------------------------------------- trigger flow
    def process_frame(
        self,
        frame: np.ndarray,
        source: str,
        force_save: bool = False,
    ) -> dict[str, Any]:
        return self.event_manager.process_frame(
            frame, source=source, save_captured_image=True, force_save=force_save
        )

    def simulate_motion(self) -> dict[str, Any]:
        """Simulate a PIR motion event, capture a webcam frame and process it."""
        if not self.is_monitoring():
            return self._failure(
                "Monitoring is not started. Start monitoring first.", "PIR_INACTIVE"
            )
        self.pir.simulate_motion()
        camera = self._ensure_camera()
        if not camera.is_connected():
            ok, message = self.connect_camera()
            if not ok:
                return self._failure(f"Camera unavailable: {message}", "CAMERA_ERROR")
        frame = camera.capture_frame()
        if frame is None:
            error = camera.status().get("error") or "Camera returned no frame."
            return self._failure(f"Camera unavailable: {error}", "CAMERA_ERROR")
        return self.process_frame(frame, source="Simulated PIR + Webcam")

    def capture_now(self, source: str = "Manual Capture") -> dict[str, Any]:
        """Capture one webcam frame immediately and run the AI pipeline."""
        camera = self._ensure_camera()
        if not camera.is_connected():
            ok, message = self.connect_camera()
            if not ok:
                return self._failure(f"Camera unavailable: {message}", "CAMERA_ERROR")
        frame = camera.capture_frame()
        if frame is None:
            error = camera.status().get("error") or "Camera returned no frame."
            return self._failure(f"Camera unavailable: {error}", "CAMERA_ERROR")
        return self.process_frame(frame, source=source, force_save=True)

    def check_webcam_motion(self, frame: np.ndarray) -> dict[str, Any] | None:
        """Optional webcam motion detection using OpenCV background subtraction.

        Returns a processing result when motion triggers a capture, else None.
        """
        if not self.is_monitoring() or frame is None:
            return None
        if self.event_manager.decision_engine.in_cooldown():
            return None
        if not self._motion_detector.detect(frame):
            return None
        result = self.process_frame(frame, source="Webcam Motion")
        return result

    def reset_motion_detector(self) -> None:
        self._motion_detector.reset()

    # ---------------------------------------------------------------- status
    def status(self) -> dict[str, Any]:
        camera_status = (
            self.camera.status()
            if self.camera is not None
            else {
                "name": SimulatedCamera.name,
                "mode": "SIMULATION",
                "device_index": self.db.get_int("camera_index", 0),
                "connected": False,
                "error": None,
            }
        )
        model_status = self.event_manager.status()["model"]
        return {
            "simulation_mode": self.db.get_bool("simulation_mode", True),
            "monitoring": self.is_monitoring(),
            "pir": self.pir.status(),
            "camera": camera_status,
            "model": model_status,
            "cooldown_remaining": round(
                self.event_manager.decision_engine.cooldown_remaining(), 1
            ),
            "esp32": self.esp32.status(),
        }

    @staticmethod
    def _failure(message: str, code: str = "ERROR") -> dict[str, Any]:
        return {
            "success": False,
            "error": message,
            "error_code": code,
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
