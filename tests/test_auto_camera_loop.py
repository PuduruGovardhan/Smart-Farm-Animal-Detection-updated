"""Regression tests for continuous automatic browser-camera detection loop."""
from __future__ import annotations

import base64
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import app  # noqa: E402


def _make_data_url(tag: bytes) -> str:
    # Unique valid-looking JPEG header bytes per frame.
    raw = b"\xff\xd8\xff\xe0" + tag + b"\xff\xd9"
    return "data:image/jpeg;base64," + base64.b64encode(raw).decode("ascii")


def _new_state() -> dict:
    return {
        "auto_cam_last_processed_id": 0,
        "auto_cam_last_ack_id": 0,
        "auto_cam_last_photo_hash": "",
        "auto_cam_last_status_event_id": 0,
        "auto_cam_error_count": 0,
        "auto_cam_last_error": None,
        "auto_cam_paused": False,
        "auto_cam_capture_count": 0,
        "auto_cam_processed_count": 0,
        "auto_cam_skipped_count": 0,
        "auto_cam_last_success_summary": "-",
        "auto_cam_proc_state": "idle",
        "auto_cam_status": "active",
        "auto_cam_status_error": "",
        "auto_cam_running": True,
    }


def _ok_result(detections: list[dict] | None = None) -> dict:
    dets = detections or []
    return {
        "success": True,
        "error": None,
        "detections": dets,
        "cloud_count": len(dets),
        "decision": {"event_type": "NO_RELEVANT_INTRUSION" if not dets else "ANIMAL_INTRUSION"},
    }


def test_12_sequential_frames_mixed_outcomes_and_reruns():
    state = _new_state()
    calls: list[str] = []

    def fake_detect(jpeg_bytes, *, filename, source, connect_timeout, read_timeout, force_save):
        calls.append(filename)
        assert source == app.LIVE_CLOUD_SOURCE
        assert connect_timeout == app.LIVE_CLOUD_CONNECT_TIMEOUT_S
        assert read_timeout == app.LIVE_CLOUD_READ_TIMEOUT_S
        assert force_save is False
        n = int(filename.rsplit("_", 1)[1].split(".")[0])
        if n in (2, 7):
            return _ok_result([])  # zero detections
        if n == 4:
            return {"success": False, "error": "Google Colab Cloud AI took too long to respond."}
        if n == 6:
            raise RuntimeError("Unexpected transient failure")
        if n == 9:
            return _ok_result([{"class_name": "person", "category": "HUMAN", "confidence": 0.94}])
        return _ok_result([{"class_name": "cow", "category": "ANIMAL", "confidence": 0.91}])

    # Simulate 12 sequential frames + an extra Streamlit rerun after every frame.
    for frame_id in range(1, 13):
        payload = {
            "type": "frame",
            "frame_id": frame_id,
            "data_url": _make_data_url(f"frame-{frame_id}".encode("ascii")),
        }
        out = app._process_auto_camera_payload(
            payload, state, running=True, colab_ready=True, detect_fn=fake_detect, now_str=f"15:00:{frame_id:02d}"
        )
        assert out["needs_rerun"] is True
        assert state["auto_cam_last_ack_id"] == frame_id
        assert state["auto_cam_last_processed_id"] == frame_id
        if frame_id in (4, 6):
            assert out["action"] == "processed_error"
            assert state["auto_cam_paused"] is False  # recoverable errors do not pause
        else:
            assert out["action"] == "processed_ok"
            assert state["auto_cam_error_count"] == 0

        # Duplicate rerun with the SAME frame payload -> must be ignored without re-calling Colab.
        rerun_out = app._process_auto_camera_payload(
            payload, state, running=True, colab_ready=True, detect_fn=fake_detect
        )
        assert rerun_out["needs_rerun"] is False
        assert rerun_out["action"] == "none"

    assert len(calls) == 12
    assert state["auto_cam_capture_count"] == 12
    assert state["auto_cam_processed_count"] == 12
    assert state["auto_cam_skipped_count"] == 0
    assert state["auto_cam_last_ack_id"] == 12
    assert "Cow" in state["auto_cam_last_success_summary"]


def test_duplicate_sha256_skipped_but_failed_frame_retries():
    state = _new_state()
    calls = 0
    same_url = _make_data_url(b"static-scene")

    def fail_once(jpeg_bytes, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return {"success": False, "error": "Temporary timeout"}
        return _ok_result([{"class_name": "dog", "category": "ANIMAL", "confidence": 0.85}])

    # Frame 1 fails -> acked, hash NOT stored as successful!
    o1 = app._process_auto_camera_payload(
        {"type": "frame", "frame_id": 1, "data_url": same_url},
        state, running=True, colab_ready=True, detect_fn=fail_once, now_str="15:01:00",
    )
    assert o1["action"] == "processed_error"
    assert state["auto_cam_last_ack_id"] == 1
    assert state["auto_cam_last_photo_hash"] == ""

    # Frame 2 has identical bytes -> MUST retry (not skipped!) and succeed!
    o2 = app._process_auto_camera_payload(
        {"type": "frame", "frame_id": 2, "data_url": same_url},
        state, running=True, colab_ready=True, detect_fn=fail_once, now_str="15:01:03",
    )
    assert o2["action"] == "processed_ok"
    assert state["auto_cam_last_ack_id"] == 2
    assert calls == 2

    # Frame 3 has identical bytes to successful Frame 2 -> skipped AND acked!
    o3 = app._process_auto_camera_payload(
        {"type": "frame", "frame_id": 3, "data_url": same_url},
        state, running=True, colab_ready=True, detect_fn=fail_once,
    )
    assert o3["action"] == "skipped_duplicate"
    assert state["auto_cam_last_ack_id"] == 3
    assert state["auto_cam_skipped_count"] == 1
    assert calls == 2


def test_3_consecutive_errors_pause_and_resume_continues():
    state = _new_state()
    calls = 0

    def flaky(jpeg_bytes, **kwargs):
        nonlocal calls
        calls += 1
        if calls <= 3:
            return {"success": False, "error": "Colab disconnected"}
        return _ok_result([])

    for i in range(1, 4):
        o = app._process_auto_camera_payload(
            {"type": "frame", "frame_id": i, "data_url": _make_data_url(f"err-{i}".encode())},
            state, running=True, colab_ready=True, detect_fn=flaky,
        )
        assert state["auto_cam_last_ack_id"] == i
        assert o["action"] == "processed_error"

    assert state["auto_cam_paused"] is True
    assert state["auto_cam_proc_state"] == "paused"

    # While paused, frame 4 is skipped but still acknowledged.
    o4 = app._process_auto_camera_payload(
        {"type": "frame", "frame_id": 4, "data_url": _make_data_url(b"while-paused")},
        state, running=True, colab_ready=True, detect_fn=flaky,
    )
    assert o4["action"] == "skipped_paused"
    assert state["auto_cam_last_ack_id"] == 4
    assert calls == 3

    # Simulate Resume Cloud AI click -> frame 5 processes normally!
    state["auto_cam_paused"] = False
    state["auto_cam_error_count"] = 0
    o5 = app._process_auto_camera_payload(
        {"type": "frame", "frame_id": 5, "data_url": _make_data_url(b"after-resume")},
        state, running=True, colab_ready=True, detect_fn=flaky, now_str="15:02:00",
    )
    assert o5["action"] == "processed_ok"
    assert state["auto_cam_last_ack_id"] == 5
    assert state["auto_cam_last_success_summary"] == "15:02:00 · 0 detections"


def test_fatal_auth_error_pauses_immediately_and_acks():
    state = _new_state()
    o = app._process_auto_camera_payload(
        {"type": "frame", "frame_id": 1, "data_url": _make_data_url(b"auth-fail")},
        state,
        running=True,
        colab_ready=True,
        detect_fn=lambda *a, **kw: {
            "success": False,
            "error": "Cloud API authentication failed (HTTP 401).",
        },
    )
    assert o["action"] == "processed_error"
    assert o["pause_message"] is not None
    assert state["auto_cam_paused"] is True
    assert state["auto_cam_last_ack_id"] == 1


def test_invalid_frame_still_acks():
    state = _new_state()
    o = app._process_auto_camera_payload(
        {"type": "frame", "frame_id": 1, "data_url": "corrupt"},
        state,
        running=True,
        colab_ready=True,
        detect_fn=lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not call API")),
    )
    assert o["action"] == "skipped_invalid"
    assert state["auto_cam_last_ack_id"] == 1
    assert state["auto_cam_skipped_count"] == 1


def test_iframe_remount_keeps_monotonic_frame_ids():
    """Simulate the exact bug where an alert caused iframe remount after Frame #1."""
    state = _new_state()
    # Frame #1 from original iframe succeeds (e.g. detects a cow/person -> triggers alert).
    o1 = app._process_auto_camera_payload(
        {"type": "frame", "frame_id": 1, "data_url": _make_data_url(b"first")},
        state,
        running=True,
        colab_ready=True,
        detect_fn=lambda *a, **kw: _ok_result(
            [{"class_name": "cow", "category": "ANIMAL", "confidence": 0.92}]
        ),
    )
    assert o1["action"] == "processed_ok"
    assert state["auto_cam_last_ack_id"] == 1

    # Simulate remounted JS component initializing with nextFrameId=0, then syncing last_ack_id.
    js_next_frame_id = 0
    js_last_ack_seen = 0
    last_ack_id = state["auto_cam_last_ack_id"]
    if last_ack_id > js_next_frame_id:
        js_next_frame_id = last_ack_id
    if last_ack_id > js_last_ack_seen:
        js_last_ack_seen = last_ack_id

    # Next 10 captures must be frame IDs 2..11 and all process cleanly!
    for idx in range(10):
        js_next_frame_id = max(js_next_frame_id, js_last_ack_seen) + 1
        out = app._process_auto_camera_payload(
            {
                "type": "frame",
                "frame_id": js_next_frame_id,
                "data_url": _make_data_url(f"after-remount-{idx}".encode()),
            },
            state,
            running=True,
            colab_ready=True,
            detect_fn=lambda *a, **kw: _ok_result([]),
        )
        assert out["action"] == "processed_ok", (js_next_frame_id, out)
        js_last_ack_seen = state["auto_cam_last_ack_id"]

    assert state["auto_cam_processed_count"] == 11
    assert state["auto_cam_last_ack_id"] == 11


def test_component_html_handshake_and_security():
    html = (ROOT / "components" / "auto_camera" / "index.html").read_text(encoding="utf-8")
    for forbidden in ("COLAB_API_KEY", "COLAB_API_URL", "X-API-Key", "fetch(", "XMLHttpRequest", "http://", "https://"):
        assert forbidden not in html, f"Forbidden token in index.html: {forbidden}"
    for required in (
        "syncCountersFromArgs",
        "last_status_event_id",
        "lastAckSeen",
        "Math.max(nextFrameId, lastAckSeen) + 1",
        "last_ack_id",
        "inFlight",
        "inFlightFrameId",
        "streamlit:componentReady",
        "streamlit:setComponentValue",
        "t.stop()",
    ):
        assert required in html, f"Missing token in index.html: {required}"


if __name__ == "__main__":
    test_12_sequential_frames_mixed_outcomes_and_reruns()
    test_duplicate_sha256_skipped_but_failed_frame_retries()
    test_3_consecutive_errors_pause_and_resume_continues()
    test_fatal_auth_error_pauses_immediately_and_acks()
    test_invalid_frame_still_acks()
    test_iframe_remount_keeps_monotonic_frame_ids()
    test_component_html_handshake_and_security()
    print("ALL AUTO-CAMERA LOOP REGRESSION TESTS PASSED!")
