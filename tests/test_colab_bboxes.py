"""Tests for Colab Cloud AI bounding-box response parsing and drawing."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.colab_client import ColabCloudClient  # noqa: E402
from core.decision_engine import DecisionEngine  # noqa: E402
from core.event_manager import EventManager  # noqa: E402
from database.db import Database  # noqa: E402
from detection.classification import CATEGORY_COLORS_BGR, CATEGORY_ANIMAL, CATEGORY_HUMAN  # noqa: E402
from detection.image_processing import draw_detections  # noqa: E402


def _mock_colab_post(payload: dict, status_code: int = 200):
    resp = MagicMock(status_code=status_code)
    resp.json.return_value = payload
    return resp


def test_colab_parsing_preserves_fields_and_distinguishes_person():
    payload = {
        "success": True,
        "count": 2,
        "image_width": 640,
        "image_height": 480,
        "detections": [
            {
                "animal": "cow",
                "class_name": "cow",
                "confidence": 0.9234,
                "bbox": {"x1": 100, "y1": 80, "x2": 320, "y2": 360},
            },
            {
                # Even if a server mistakenly populates `animal` for a person,
                # the client must never label a person as an animal.
                "animal": "person",
                "class_name": "person",
                "confidence": 0.87,
                "bbox": {"x1": 350, "y1": 50, "x2": 500, "y2": 420},
            },
        ],
    }
    client = ColabCloudClient(base_url="https://demo.trycloudflare.com", api_key="k-test")
    with patch("backend.colab_client.requests.post", return_value=_mock_colab_post(payload)):
        res = client.detect_image_bytes(b"fake-jpeg", filename="cam.jpg")

    assert res["success"] is True
    assert res["count"] == 2
    assert res["image_width"] == 640
    assert res["image_height"] == 480

    cow, person = res["detections"]
    assert cow["animal"] == "cow"
    assert cow["class_name"] == "cow"
    assert cow["category"] == CATEGORY_ANIMAL
    assert cow["confidence"] == 0.9234
    assert cow["bbox"] == {"x1": 100.0, "y1": 80.0, "x2": 320.0, "y2": 360.0}
    assert cow["image_width"] == 640
    assert cow["image_height"] == 480

    assert person["class_name"] == "person"
    assert person["animal"] == ""
    assert person["category"] == CATEGORY_HUMAN
    assert person["confidence"] == 0.87
    assert person["bbox"] == {"x1": 350.0, "y1": 50.0, "x2": 500.0, "y2": 420.0}
    assert person["image_width"] == 640
    assert person["image_height"] == 480


def test_colab_parsing_ignores_malformed_bboxes():
    payload = {
        "success": True,
        "count": 3,
        "image_width": 640,
        "image_height": 480,
        "detections": [
            {"animal": "dog", "class_name": "dog", "confidence": 0.9, "bbox": {"x1": 10, "y1": 20}},
            {"animal": "cat", "class_name": "cat", "confidence": 0.8, "bbox": {"x1": 100, "y1": 100, "x2": 50, "y2": 200}},
            {"animal": "horse", "class_name": "horse", "confidence": 0.75},
        ],
    }
    client = ColabCloudClient(base_url="https://demo.trycloudflare.com", api_key="k-test")
    with patch("backend.colab_client.requests.post", return_value=_mock_colab_post(payload)):
        res = client.detect_image_bytes(b"fake-jpeg")

    assert res["success"] is True
    assert len(res["detections"]) == 3
    assert all(d["bbox"] is None for d in res["detections"])


def test_draw_detections_scales_dict_bboxes_to_frame_size():
    # Frame is 320x240 (half the API's 640x480 dimensions).
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    detections = [
        {
            "animal": "cow",
            "class_name": "cow",
            "category": CATEGORY_ANIMAL,
            "confidence": 0.91,
            "bbox": {"x1": 200, "y1": 100, "x2": 400, "y2": 300},
            "image_width": 640,
            "image_height": 480,
        }
    ]
    annotated = draw_detections(frame, detections, source_width=640, source_height=480)
    assert annotated.shape == frame.shape
    # Scaled coordinates should be (100, 50) -> (200, 150)
    expected_color = np.array(CATEGORY_COLORS_BGR[CATEGORY_ANIMAL], dtype=np.uint8)
    assert np.array_equal(annotated[100, 100], expected_color)
    assert np.array_equal(annotated[100, 200], expected_color)
    # Unscaled coordinate (200, 200) must remain untouched black background.
    assert np.array_equal(annotated[200, 200], np.array([0, 0, 0], dtype=np.uint8))


def test_draw_detections_distinguishes_person_and_animal_colors():
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    detections = [
        {
            "animal": "",
            "class_name": "person",
            "category": CATEGORY_HUMAN,
            "confidence": 0.95,
            "bbox": {"x1": 20, "y1": 40, "x2": 120, "y2": 200},
        },
        {
            "animal": "dog",
            "class_name": "dog",
            "category": CATEGORY_ANIMAL,
            "confidence": 0.88,
            "bbox": [180, 50, 290, 200],  # legacy sequence format
        },
    ]
    annotated = draw_detections(frame, detections)
    assert np.array_equal(
        annotated[120, 20], np.array(CATEGORY_COLORS_BGR[CATEGORY_HUMAN], dtype=np.uint8)
    )
    assert np.array_equal(
        annotated[120, 180], np.array(CATEGORY_COLORS_BGR[CATEGORY_ANIMAL], dtype=np.uint8)
    )
    assert not np.array_equal(
        np.array(CATEGORY_COLORS_BGR[CATEGORY_HUMAN]),
        np.array(CATEGORY_COLORS_BGR[CATEGORY_ANIMAL]),
    )


def test_event_manager_external_detections_sets_has_bboxes_and_person_alert():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        db = Database(tmp / "bbox.db")
        db.set_setting("image_storage_dir", str(tmp / "imgs"))
        db.set_setting("alert_sound", "false")
        em = EventManager(db=db, detector=None, load_detector=False, decision_engine=DecisionEngine(10.0))

        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        detections = [
            {
                "animal": "",
                "class_name": "person",
                "category": CATEGORY_HUMAN,
                "confidence": 0.94,
                "bbox": {"x1": 40, "y1": 60, "x2": 220, "y2": 380},
                "image_width": 640,
                "image_height": 480,
            }
        ]
        res = em.process_external_detections(
            frame,
            detections,
            source="Laptop Browser Camera (Colab Cloud AI)",
            cloud_count=1,
            source_width=640,
            source_height=480,
            force_save=True,
            trigger_alert=True,
        )
        assert res["success"] is True
        assert res["has_bboxes"] is True
        assert res["image_width"] == 640
        assert res["image_height"] == 480
        assert res["decision"]["event_type"] == "HUMAN_INTRUSION"
        assert res["decision"]["human_count"] == 1
        assert res["decision"]["animal_count"] == 0
        assert not np.array_equal(res["annotated"], frame)

    # Confirm zero local PyTorch / Ultralytics / ObjectDetector imports.
    for mod in ("torch", "ultralytics", "detection.object_detection"):
        assert mod not in sys.modules, f"{mod} must not be imported in Cloud AI mode"


if __name__ == "__main__":
    test_colab_parsing_preserves_fields_and_distinguishes_person()
    test_colab_parsing_ignores_malformed_bboxes()
    test_draw_detections_scales_dict_bboxes_to_frame_size()
    test_draw_detections_distinguishes_person_and_animal_colors()
    test_event_manager_external_detections_sets_has_bboxes_and_person_alert()
    print("ALL COLAB BBOX TESTS PASSED!")
