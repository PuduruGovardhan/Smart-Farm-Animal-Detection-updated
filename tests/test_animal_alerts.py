"""Tests for automatic animal alerts, confidence, monotonic IDs, and sound dedup."""
from __future__ import annotations

import pathlib
import sys
import tempfile
from unittest.mock import patch

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import app  # noqa: E402
from alerts.local_alert import LocalAlertSystem  # noqa: E402
from core.decision_engine import DecisionEngine  # noqa: E402
from core.event_manager import EventManager  # noqa: E402
from database.db import Database  # noqa: E402
from detection.classification import CATEGORY_ANIMAL, CATEGORY_HUMAN, CATEGORY_OTHER  # noqa: E402


def test_build_alert_includes_confidence_event_id_and_animal_name():
    decision = {
        "event_type": "ANIMAL_INTRUSION",
        "detection_status": "ANIMAL INTRUSION",
        "is_intrusion": True,
        "message": "ANIMAL INTRUSION DETECTED - 2 animal(s): cow x2.",
        "human_count": 0,
        "animal_count": 2,
        "object_count": 2,
        "object_class": "cow x2",
        "labels": ["cow"],
        "confidence": 0.9234,
        "alert_level": "MEDIUM",
    }
    alert = LocalAlertSystem.build_alert(decision, timestamp="2026-12-26 15:20:00", event_id=7)
    assert alert is not None
    assert alert["event_id"] == 7
    assert isinstance(alert["event_id"], int)
    assert alert["confidence"] == 0.9234
    assert alert["confidence_pct"] == 92.3
    assert alert["animal_name"] == "Cow"
    assert alert["object_class"] == "cow x2"
    assert alert["object_count"] == 2
    assert alert["alert_level"] == "MEDIUM"
    assert alert["timestamp"] == "2026-12-26 15:20:00"


def test_build_alert_never_labels_person_as_animal():
    decision = {
        "event_type": "HUMAN_INTRUSION",
        "detection_status": "HUMAN INTRUSION",
        "is_intrusion": True,
        "message": "HUMAN INTRUSION DETECTED - 1 person(s) detected.",
        "human_count": 1,
        "animal_count": 0,
        "object_count": 1,
        "object_class": "person x1",
        "labels": ["person"],
        "confidence": 0.96,
        "alert_level": "HIGH",
    }
    alert = LocalAlertSystem.build_alert(decision, event_id=12)
    assert alert is not None
    assert alert["animal_name"] == ""
    assert alert["event_id"] == 12
    assert alert["alert_level"] == "HIGH"
    assert alert["confidence_pct"] == 96.0


def test_build_alert_rejects_non_integer_or_non_positive_event_id():
    decision = {
        "event_type": "ANIMAL_INTRUSION",
        "detection_status": "ANIMAL INTRUSION",
        "is_intrusion": True,
        "message": "test",
        "human_count": 0,
        "animal_count": 1,
        "object_count": 1,
        "object_class": "dog x1",
        "labels": ["dog"],
        "confidence": 0.8,
        "alert_level": "MEDIUM",
    }
    assert LocalAlertSystem.build_alert(decision, event_id="abc")["event_id"] is None
    assert LocalAlertSystem.build_alert(decision, event_id=0)["event_id"] is None
    assert LocalAlertSystem.build_alert(decision, event_id=-5)["event_id"] is None
    assert LocalAlertSystem.build_alert(decision, event_id=True)["event_id"] is None


def test_event_manager_assigns_monotonic_event_ids_and_respects_play_server_sound():
    with tempfile.TemporaryDirectory() as td:
        tmp = pathlib.Path(td)
        db = Database(tmp / "alerts.db")
        db.set_setting("image_storage_dir", str(tmp / "imgs"))
        db.set_setting("cooldown_seconds", "0")
        db.set_setting("alert_sound", "true")
        db.set_setting("alert_muted", "false")
        em = EventManager(
            db=db,
            detector=None,
            load_detector=False,
            decision_engine=DecisionEngine(cooldown_seconds=0.0),
        )
        frame = np.zeros((160, 200, 3), dtype=np.uint8)
        cow_det = [{"class_name": "cow", "animal": "cow", "category": CATEGORY_ANIMAL, "confidence": 0.88}]
        person_det = [{"class_name": "person", "animal": "", "category": CATEGORY_HUMAN, "confidence": 0.95}]
        car_det = [{"class_name": "car", "animal": "", "category": CATEGORY_OTHER, "confidence": 0.81}]

        with patch.object(em.alert_system, "play_sound", return_value=True) as ps_mock:
            r1 = em.process_external_detections(frame, cow_det, play_server_sound=False)
            r2 = em.process_external_detections(frame, person_det, play_server_sound=False)
            r3 = em.process_external_detections(frame, car_det, play_server_sound=False)
            # Server sound must NOT play when play_server_sound=False (avoids double sound with browser).
            ps_mock.assert_not_called()

            assert r1["alert"] is not None
            assert r2["alert"] is not None
            assert r3["alert"] is None
            assert isinstance(r1["alert"]["event_id"], int)
            assert isinstance(r2["alert"]["event_id"], int)
            assert r2["alert"]["event_id"] > r1["alert"]["event_id"]
            assert r1["alert"]["confidence_pct"] == 88.0
            assert r2["alert"]["confidence_pct"] == 95.0

            # When play_server_sound=True (default for local desktop), winsound path runs.
            r4 = em.process_external_detections(frame, cow_det)
            assert r4["sound_played"] is True
            assert ps_mock.call_count == 1

            # Alert history reuses detection_events without a separate table.
            intrusions = db.get_events(category="intrusion")
            assert len(intrusions) == 3  # 2 cows + 1 person (car excluded)


def test_browser_sound_dedup_logic_and_isolation():
    html = (ROOT / "components" / "auto_camera" / "index.html").read_text(encoding="utf-8")
    for forbidden in ("COLAB_API_KEY", "COLAB_API_URL", "X-API-Key", "fetch(", "XMLHttpRequest", "http://", "https://"):
        assert forbidden not in html, f"Forbidden token in index.html: {forbidden}"
    for required in (
        "SOUND_PATTERNS",
        "unlockAudio",
        "playAlertSound",
        "maybePlayAlertFromArgs",
        "alert_event_id",
        "alert_enabled",
        "alert_muted",
        "alert_volume",
        "alert_sound_name",
        "server_sound_played",
        "lastPlayedAlertId",
        "alertSeeded",
        "AudioContext",
    ):
        assert required in html, f"Missing sound token in index.html: {required}"

    # Simulate JS maybePlayAlertFromArgs deduplication across reruns & new alerts.
    last_played = 0
    seeded = False
    played: list[int] = []

    def sim_render(alert_id, enabled=True, muted=False, volume=70, server_played=False, want_active=True):
        nonlocal last_played, seeded
        if not seeded:
            last_played = alert_id
            seeded = True
            return
        if alert_id <= last_played:
            return
        last_played = alert_id
        if want_active and enabled and not muted and not server_played and volume > 0:
            played.append(alert_id)

    sim_render(5)               # Seed with pre-existing alert -> must NOT play
    sim_render(5)               # Unrelated rerun -> must NOT play
    sim_render(6)               # New alert #6 -> plays once
    sim_render(6)               # Unrelated rerun -> must NOT replay
    sim_render(7, muted=True)   # Muted alert #7 -> skipped, ID consumed
    sim_render(7, muted=False)  # Unmuted rerun later -> must NOT retroactively blast #7
    sim_render(8, server_played=True)  # winsound already played -> skip browser sound
    sim_render(9, volume=80)    # New alert #9 -> plays once
    assert played == [6, 9], played


def test_push_result_assigns_monotonic_alert_ids():
    fake_state: dict = {}
    with patch.object(app.st, "session_state", fake_state):
        app.push_result(
            {"alert": {"event_id": 10, "message": "a"}, "sound_played": False}, "live_result"
        )
        assert fake_state["auto_cam_alert_event_id"] == 10
        assert fake_state["auto_cam_server_sound_played"] is False

        # Missing or stale event_id still increments monotonically.
        app.push_result({"alert": {"event_id": None, "message": "b"}, "sound_played": False}, "live_result")
        assert fake_state["auto_cam_alert_event_id"] == 11

        app.push_result({"alert": {"event_id": 3, "message": "c"}, "sound_played": True}, "live_result")
        assert fake_state["auto_cam_alert_event_id"] == 12
        assert fake_state["auto_cam_server_sound_played"] is True

        app.push_result({"alert": {"event_id": 25, "message": "d"}, "sound_played": False}, "live_result")
        assert fake_state["auto_cam_alert_event_id"] == 25


if __name__ == "__main__":
    test_build_alert_includes_confidence_event_id_and_animal_name()
    test_build_alert_never_labels_person_as_animal()
    test_build_alert_rejects_non_integer_or_non_positive_event_id()
    test_event_manager_assigns_monotonic_event_ids_and_respects_play_server_sound()
    test_browser_sound_dedup_logic_and_isolation()
    test_push_result_assigns_monotonic_alert_ids()
    print("ALL ANIMAL ALERT TESTS PASSED!")
