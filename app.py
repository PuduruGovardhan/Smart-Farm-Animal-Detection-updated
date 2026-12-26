"""SFIDS - Smart Farm Intrusion Detection System (Streamlit dashboard).

Offline-first farm monitoring prototype. Runs with a laptop webcam and a
simulated PIR sensor. The architecture is ready for future ESP32-CAM and real
PIR hardware (see hardware/esp32_controller.py).
"""
from __future__ import annotations

import base64
from datetime import date, datetime
import hashlib
from html import escape as esc
import os
from pathlib import Path
import sys
import time
from typing import Any

import streamlit as st

from backend.client import BackendClient
from backend.colab_client import ColabCloudClient, is_colab_configured
from core.event_manager import EventManager
from database.db import Database, DatabaseError, EventRecord
from detection.classification import CATEGORY_COLORS_HEX
from detection.image_processing import (
    ImageProcessingError,
    bgr_to_rgb,
    draw_detections,
    encode_jpeg,
    load_image,
    load_image_from_bytes,
)
from simulation.simulation_manager import SimulationManager
from utils.config import (
    ALERT_SOUNDS,
    BASE_DIR,
    DEFAULT_ALERT_SOUND,
    DEFAULT_SETTINGS,
    ensure_directories,
    resolve_path,
    resolve_sound_name,
)

PAGES = [
    "Dashboard",
    "Live Monitoring",
    "AI Detection",
    "Detection History",
    "Hardware Simulation",
    "Hardware Setup Guide",
    "Settings",
]

# ---------------------------------------------------------------------------
# Page config and cached resources
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="SFIDS | Smart Farm Intrusion Detection",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner=False)
def get_db() -> Database:
    ensure_directories()
    return Database()


@st.cache_resource(show_spinner=False)
def get_manager() -> SimulationManager:
    """Create one shared simulation manager (lazily imports local YOLO detector)."""
    from detection.object_detection import get_detector

    ensure_directories()
    db = get_db()
    detector = get_detector(
        db.get_model_path(), db.get_float("confidence_threshold", 0.45)
    )
    event_manager = EventManager(db=db, detector=detector)
    return SimulationManager(db=db, event_manager=event_manager)


@st.cache_resource(show_spinner=False)
def get_cloud_event_manager() -> EventManager:
    """Event manager for cloud AI modes (never imports ObjectDetector/YOLO/PyTorch)."""
    ensure_directories()
    db = get_db()
    return EventManager(db=db, detector=None, load_detector=False)


@st.cache_resource(show_spinner=False)
def get_cloud_manager() -> SimulationManager:
    """Simulation manager backed by the cloud-only event manager (zero PyTorch)."""
    ensure_directories()
    db = get_db()
    return SimulationManager(db=db, event_manager=get_cloud_event_manager())


# ---------------------------------------------------------------------------
# Styling (light, child-friendly farm theme: soft green, light blue, white,
# gentle yellow accents, rounded cards, system fonts only)
# ---------------------------------------------------------------------------
CSS = """
:root {
  --bg: #f5faf5; --panel: #ffffff; --panel2: #eef6ef; --border: #d7e8da;
  --text: #22352b; --muted: #5e7a68; --green: #3a9b5c; --blue: #2f7fc1;
  --pink: #d9537a; --cyan: #2e8fa8; --amber: #c98a1b; --purple: #7b6bc9;
  --yellow: #f6d55c;
}
html, body, [class*="css"] { font-family: "Segoe UI", "Inter", system-ui, -apple-system, sans-serif; }
.stApp { background: #f5faf5; color: #22352b; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"] { right: 1rem; }
#MainMenu, footer { visibility: hidden; }
.block-container { padding: 1.4rem 2.2rem 3rem 2.2rem; max-width: 1480px; }
h1, h2, h3, h4, h5 { color: #22352b !important; letter-spacing: -0.01em; }

/* Sidebar */
[data-testid="stSidebar"] { background: #ffffff; border-right: 1px solid #d7e8da; }
[data-testid="stSidebar"] > div:first-child { padding-top: 1.1rem; }
[data-testid="stSidebar"] [role="radiogroup"] { gap: 4px; }
[data-testid="stSidebar"] [role="radiogroup"] label {
  display: flex; align-items: center; width: 100%; padding: 9px 12px; margin: 0;
  border-radius: 12px; border: 1px solid transparent; cursor: pointer;
  transition: background 0.15s ease, border-color 0.15s ease;
}
[data-testid="stSidebar"] [role="radiogroup"] label:hover { background: #f0f8f2; }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
  background: #eaf6ee; border-color: #9fd3b0;
}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p { color: #2c7a45 !important; font-weight: 700; }
[data-testid="stSidebar"] [role="radiogroup"] label p { font-size: 0.94rem; color: #33495a; }
[data-testid="stSidebar"] [role="radiogroup"] input { display: none; }
[data-testid="stSidebar"] [role="radiogroup"] div[data-testid="stMarkdownContainer"] { width: 100%; }

/* Buttons */
.stButton > button, .stDownloadButton > button {
  background: #ffffff; color: #2f7f4a; border: 1px solid #bfe0c9; border-radius: 12px;
  font-weight: 600; padding: 0.48rem 0.95rem; transition: all 0.15s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
  border-color: #3a9b5c; background: #eef8f0; color: #236a3c;
}
.stButton > button:disabled { opacity: 0.5; color: #7b9182; border-color: #d7e8da; background: #f3f7f4; }
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] {
  background: #3a9b5c; color: #ffffff; border-color: #3a9b5c; font-weight: 700;
}
.stButton > button[kind="primary"]:hover { background: #2f8a4e; color: #ffffff; }

/* Inputs */
.stTextInput input, .stNumberInput input, .stDateInput input, .stTextArea textarea {
  background: #ffffff !important; color: #22352b !important; border-color: #cfe3d3 !important;
  border-radius: 10px !important;
}
.stSelectbox div[data-baseweb="select"] > div, .stMultiSelect div[data-baseweb="select"] > div {
  background: #ffffff !important; border-color: #cfe3d3 !important; color: #22352b !important;
  border-radius: 10px !important;
}
[data-testid="stFileUploader"] section {
  background: #fbfdfb; border: 1px dashed #b9d9c1; border-radius: 14px; padding: 1rem;
}
[data-testid="stFileUploader"] section:hover { border-color: #3a9b5c; }
[data-testid="stExpander"] { background: #ffffff; border: 1px solid #d7e8da; border-radius: 14px; }
[data-testid="stExpander"] summary { color: #2f7f4a; font-weight: 600; }
[data-testid="stVerticalBlockBorderWrapper"] { border-color: #d7e8da !important; border-radius: 16px !important; background: rgba(255,255,255,0.7); }
[data-testid="stAlert"] { border-radius: 12px; }
hr { border-color: #d7e8da; }

/* Custom components */
.sf-brand { display: flex; align-items: center; gap: 10px; margin-bottom: 2px; }
.sf-logo { width: 40px; height: 40px; border-radius: 12px; background: #eaf6ee;
  border: 1px solid #bfe0c9; display: flex; align-items: center; justify-content: center; font-size: 1.25rem; }
.sf-brand-title { font-size: 1.24rem; font-weight: 800; color: #22352b; letter-spacing: 0.02em; line-height: 1.1; }
.sf-brand-sub { font-size: 0.72rem; color: #5e7a68; letter-spacing: 0.04em; text-transform: uppercase; }
.sf-header { display: flex; justify-content: space-between; align-items: flex-end; gap: 16px; flex-wrap: wrap;
  padding-bottom: 14px; margin-bottom: 16px; border-bottom: 1px solid #d7e8da; }
.sf-title { font-size: 1.85rem; font-weight: 800; margin: 0; line-height: 1.15; color: #22352b; }
.sf-subtitle { color: #5e7a68; margin-top: 4px; font-size: 0.95rem; }
.sf-badge-row { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
.sf-badge { display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 0.68rem;
  font-weight: 700; letter-spacing: 0.05em; text-transform: uppercase; border: 1px solid; white-space: nowrap; }
.sf-badge.green { color: #2c7a45; border-color: #a7d8b6; background: #eaf6ee; }
.sf-badge.pink { color: #b84067; border-color: #f2b8c9; background: #fdeef2; }
.sf-badge.cyan { color: #237a92; border-color: #a9dbe7; background: #e9f5f9; }
.sf-badge.amber { color: #9c6b12; border-color: #f1d69a; background: #fdf6e3; }
.sf-badge.red { color: #b33a3a; border-color: #f0b3b3; background: #fdeeee; }
.sf-badge.gray { color: #5e7a68; border-color: #d7e8da; background: #f3f7f4; }
.sf-card { background: #ffffff; border: 1px solid #dcebdf; border-radius: 16px; padding: 16px 18px;
  margin-bottom: 12px; box-shadow: 0 3px 10px rgba(34,53,43,0.06); }
.sf-card.accent-green { border-top: 4px solid #3a9b5c; }
.sf-card.accent-pink { border-top: 4px solid #e2718f; }
.sf-card.accent-cyan { border-top: 4px solid #4aa3bd; }
.sf-card.accent-amber { border-top: 4px solid #e5b23c; }
.sf-card.accent-purple { border-top: 4px solid #9a8ad9; }
.sf-label { font-size: 0.70rem; text-transform: uppercase; letter-spacing: 0.09em; color: #5e7a68; font-weight: 700; }
.sf-value { font-size: 2.05rem; font-weight: 800; line-height: 1.1; margin-top: 7px; color: #22352b;
  font-family: Consolas, "Courier New", monospace; }
.sf-value.green { color: #2f8a4e; } .sf-value.pink { color: #c94b72; }
.sf-value.cyan { color: #2e8fa8; } .sf-value.amber { color: #b57a12; }
.sf-value.small { font-size: 1.28rem; }
.sf-value.white { color: #22352b; }
.sf-sub { font-size: 0.84rem; color: #5e7a68; margin-top: 5px; line-height: 1.5; }
.sf-section-title { font-size: 1.05rem; font-weight: 700; margin: 22px 0 8px 0; color: #22352b;
  display: flex; align-items: center; gap: 8px; }
.sf-section-title::before { content: ""; width: 5px; height: 17px; border-radius: 3px; background: #3a9b5c; display: inline-block; }
.sf-empty { border: 1px dashed #c7dfcf; border-radius: 16px; padding: 26px 18px; text-align: center;
  color: #5e7a68; background: #fbfdfb; font-size: 0.93rem; }
.sf-kv { display: flex; justify-content: space-between; gap: 12px; padding: 6px 0;
  border-bottom: 1px solid #e6f0e8; font-size: 0.89rem; }
.sf-kv:last-child { border-bottom: none; }
.sf-kv > span:first-child { color: #5e7a68; flex-shrink: 0; }
.sf-kv > span:last-child { color: #22352b; text-align: right; word-break: break-word; }
.sf-alert { border-radius: 16px; padding: 14px 18px; margin: 4px 0 14px 0; border: 1px solid; }
.sf-alert.human { background: #fdf0f4; border-color: #f0b6c7; }
.sf-alert.animal { background: #edf8f0; border-color: #a9d8b8; }
.sf-alert-title { font-size: 1.02rem; font-weight: 800; letter-spacing: 0.03em; color: #22352b; }
.sf-alert-msg { margin-top: 4px; font-size: 0.94rem; color: #22352b; font-weight: 600; }
.sf-mode-banner { border-radius: 12px; padding: 11px 14px; margin: 0 0 14px 0;
  border: 1px solid #f0d48f; background: #fdf6e3;
  color: #7a5a13; font-size: 0.87rem; line-height: 1.5; }
.sf-mode-banner b { color: #9c6b12; letter-spacing: 0.05em; }
.sf-mode-banner.hardware { border-color: #a9d5e3; background: #eaf5fa; color: #23657a; }
.sf-det-row { display: grid; grid-template-columns: 1.3fr auto auto; gap: 10px; align-items: center;
  padding: 6px 0; border-bottom: 1px solid #e6f0e8; font-size: 0.87rem; }
.sf-det-row:last-child { border-bottom: none; }
.sf-table { border: 1px solid #dcebdf; border-radius: 16px; overflow: hidden; background: #ffffff;
  box-shadow: 0 3px 10px rgba(34,53,43,0.05); }
.sf-tr { display: grid; grid-template-columns: 1.35fr 1.45fr 1.35fr 0.65fr 0.55fr 1.35fr; gap: 10px;
  padding: 10px 14px; border-bottom: 1px solid #edf4ee; font-size: 0.86rem; align-items: center; color: #22352b; }
.sf-tr:last-child { border-bottom: none; }
.sf-tr.sf-th { background: #f1f8f3; color: #5e7a68; font-size: 0.68rem; font-weight: 700;
  text-transform: uppercase; letter-spacing: 0.08em; }
.sf-mono { font-family: Consolas, "Courier New", monospace; font-size: 0.83rem; }
.sf-image-meta { display: flex; justify-content: space-between; align-items: center; gap: 8px;
  margin-top: 4px; font-size: 0.77rem; color: #5e7a68; }
.sf-gallery-img { border-radius: 12px; border: 1px solid #dcebdf; overflow: hidden; }
.sf-chip { display: inline-block; padding: 2px 8px; border-radius: 8px; font-size: 0.75rem;
  border: 1px solid #d7e8da; background: #f1f8f3; color: #3c5a49; margin: 0 4px 4px 0; }

/* Notes and hardware guide */
.sf-note { border-radius: 14px; padding: 13px 17px; margin: 6px 0 14px 0; border: 1px solid #f0d48f;
  background: #fff9e6; color: #6b5212; font-size: 0.92rem; line-height: 1.55; }
.sf-note b { color: #8a6a14; }
.sf-note.info { border-color: #a9d5e3; background: #eef8fc; color: #235a6b; }
.sf-note.info b { color: #1c5060; }
.sf-note.warn { border-color: #f0b6c7; background: #fdf0f4; color: #8a2f4b; }
.sf-note.warn b { color: #7a2640; }
.sf-wire-box { background: #ffffff; border: 1px solid #dcebdf; border-radius: 16px; padding: 12px;
  margin-bottom: 12px; box-shadow: 0 3px 10px rgba(34,53,43,0.05); overflow-x: auto; }
.sf-wire-box svg { display: block; width: 100%; height: auto; min-width: 660px; }
.sf-guide-list { margin: 6px 0 12px 0; padding-left: 22px; color: #22352b; font-size: 0.94rem; line-height: 1.65; }
.sf-guide-list li { margin-bottom: 5px; }
.sf-guide-code { background: #eef6ef; border: 1px solid #d7e8da; border-radius: 12px; padding: 12px 14px;
  font-family: Consolas, "Courier New", monospace; font-size: 0.82rem; color: #22352b;
  white-space: pre; overflow-x: auto; line-height: 1.55; }
@media (max-width: 980px) {
  .block-container { padding: 0.9rem 1rem 2.5rem 1rem; }
  .sf-tr { grid-template-columns: 1.3fr 1.2fr 0.8fr 0.5fr; }
  .sf-tr > :nth-child(3), .sf-tr > :nth-child(6) { display: none; }
}
"""
st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Small UI helpers
# ---------------------------------------------------------------------------
def badge(text: Any, color: str = "green") -> str:
    return f'<span class="sf-badge {color}">{esc(str(text))}</span>'


def card(label: str, value: Any, sub: str = "", accent: str = "green",
         value_class: str | None = None) -> str:
    vc = accent if value_class is None else value_class
    sub_html = f'<div class="sf-sub">{esc(sub)}</div>' if sub else ""
    return (
        f'<div class="sf-card accent-{accent}">'
        f'<div class="sf-label">{esc(label)}</div>'
        f'<div class="sf-value {vc}">{esc(str(value))}</div>{sub_html}</div>'
    )


def render_cards(cards: list[str]) -> None:
    if not cards:
        return
    cols = st.columns(len(cards), gap="medium")
    for col, item in zip(cols, cards):
        with col:
            st.markdown(item, unsafe_allow_html=True)


def show_image(image: Any, caption: str | None = None) -> None:
    """Display an image with a width argument that works on old and new Streamlit."""
    try:
        st.image(image, caption=caption, width="stretch")
    except Exception:
        try:
            st.image(image, caption=caption, use_container_width=True)
        except Exception:
            st.image(image, caption=caption)


def page_header(title: str, subtitle: str, badges_html: str = "") -> None:
    st.markdown(
        f'<div class="sf-header"><div><div class="sf-title">{esc(title)}</div>'
        f'<div class="sf-subtitle">{esc(subtitle)}</div></div>'
        f'<div class="sf-badge-row">{badges_html}</div></div>',
        unsafe_allow_html=True,
    )


def section_title(text: str) -> None:
    st.markdown(f'<div class="sf-section-title">{esc(text)}</div>', unsafe_allow_html=True)


def mode_badge_html() -> str:
    db = get_db()
    if db.get_bool("simulation_mode", True):
        return badge("Simulation mode", "amber")
    return badge("Hardware mode (placeholder)", "cyan")


def event_type_color(event_type: str) -> str:
    if event_type in ("HUMAN_INTRUSION", "MIXED_INTRUSION"):
        return "pink"
    if event_type == "ANIMAL_INTRUSION":
        return "green"
    return "cyan"


def event_type_badge(event_type: str, status: str = "") -> str:
    text = status or event_type.replace("_", " ")
    return badge(text, event_type_color(event_type))


def category_badge_class(category: str) -> str:
    return {"HUMAN": "pink", "ANIMAL": "green"}.get(category, "cyan")


def rerun_app() -> None:
    """Rerun the whole app (also when called from inside a fragment)."""
    try:
        st.rerun(scope="app")
    except TypeError:
        st.rerun()


def push_result(result: dict[str, Any], state_key: str) -> None:
    """Remember a result and its alert in session state for display after rerun."""
    st.session_state[state_key] = result
    alert = result.get("alert")
    if alert:
        st.session_state["latest_alert"] = alert
        prev_id = int(st.session_state.get("auto_cam_alert_event_id", 0))
        raw_eid = alert.get("event_id")
        if raw_eid is not None and not isinstance(raw_eid, bool):
            try:
                parsed_eid = int(raw_eid)
            except (TypeError, ValueError):
                parsed_eid = 0
        else:
            parsed_eid = 0
        # Ensure strictly monotonic integer alert ID for browser sound deduplication.
        next_alert_id = parsed_eid if parsed_eid > prev_id else (prev_id + 1)
        st.session_state["auto_cam_alert_event_id"] = next_alert_id
        st.session_state["auto_cam_server_sound_played"] = bool(result.get("sound_played"))


def render_alert_box(alert: dict[str, Any]) -> None:
    human = int(alert.get("human_count", 0))
    animal = int(alert.get("animal_count", 0))
    if human and animal:
        title, cls, color = "HUMAN + ANIMAL DETECTED ALERT", "human", CATEGORY_COLORS_HEX["HUMAN"]
    elif human:
        title, cls, color = "HUMAN DETECTED ALERT", "human", CATEGORY_COLORS_HEX["HUMAN"]
    else:
        title, cls, color = "ANIMAL DETECTED ALERT", "animal", CATEGORY_COLORS_HEX["ANIMAL"]

    severity = str(alert.get("alert_level") or ("HIGH" if human else "MEDIUM")).upper()
    sev_color = "pink" if severity == "HIGH" else ("amber" if severity == "MEDIUM" else "gray")

    if alert.get("confidence_pct") is not None:
        try:
            conf_pct = f"{float(alert['confidence_pct']):.0f}%"
        except (TypeError, ValueError):
            conf_pct = "-"
    elif alert.get("confidence") is not None:
        try:
            conf_pct = f"{float(alert['confidence']) * 100:.0f}%"
        except (TypeError, ValueError):
            conf_pct = "-"
    else:
        conf_pct = "-"

    obj_name = str(alert.get("object_class") or alert.get("animal_name") or "-")
    obj_count = int(alert.get("object_count", 0))
    event_id = alert.get("event_id")
    id_html = f" &nbsp;&middot;&nbsp; Event #{int(event_id)}" if isinstance(event_id, int) else ""

    st.markdown(
        f'<div class="sf-alert {cls}">'
        f'<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap">'
        f'<div class="sf-alert-title" style="color:{color}">&#9888; {esc(title)}</div>'
        f'{badge(f"Severity: {severity}", sev_color)}'
        f'</div>'
        f'<div class="sf-alert-msg">{esc(alert.get("message", ""))}</div>'
        f'<div class="sf-sub">'
        f'Object(s): <b>{esc(obj_name)}</b> (count: {obj_count}) &nbsp;&middot;&nbsp; '
        f'Confidence: <b>{esc(conf_pct)}</b> &nbsp;&middot;&nbsp; '
        f'Time: <b>{esc(alert.get("timestamp", ""))}</b>{id_html}'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_global_alert() -> None:
    alert = st.session_state.get("latest_alert")
    if not alert:
        return
    left, right = st.columns([0.88, 0.12])
    with left:
        render_alert_box(alert)
    with right:
        if st.button("Dismiss alert", key="dismiss_alert", width="stretch"):
            st.session_state.pop("latest_alert", None)
            rerun_app()


def render_result_block(result: dict[str, Any] | None) -> None:
    """Show annotated image, detections and decision info for a pipeline result."""
    if not result:
        return
    if not result.get("success"):
        st.error(result.get("error") or "Processing failed.")
        return
    decision = result.get("decision") or {}
    detections = result.get("detections") or []
    alert = result.get("alert")
    if alert:
        render_alert_box(alert)
    if result.get("suppressed"):
        st.warning(
            "Duplicate event suppressed by the cooldown period. "
            + str(decision.get("reason", ""))
        )
    elif decision.get("object_count", 0) == 0:
        st.info("No objects were detected above the confidence threshold.")

    left, right = st.columns([1.35, 1], gap="large")
    with left:
        if result.get("annotated") is not None:
            show_image(bgr_to_rgb(result["annotated"]), caption="Annotated detection result")
    with right:
        det_rows = ""
        for det in detections:
            cat = str(det.get("category", "OTHER"))
            color = CATEGORY_COLORS_HEX.get(cat, "#66d9ef")
            det_rows += (
                f'<div class="sf-det-row">'
                f'<span style="font-weight:600">{esc(str(det.get("class_name", "?")))}</span>'
                f'{badge(cat, category_badge_class(cat))}'
                f'<span class="sf-mono" style="color:{color}">'
                f'{float(det.get("confidence", 0.0)) * 100:.0f}%</span></div>'
            )
        if not det_rows:
            det_rows = '<div class="sf-sub">No objects above the confidence threshold.</div>'

        if result.get("event_id"):
            ev = result.get("event") or {}
            event_line = f"Event #{result['event_id']} at {ev.get('timestamp', '')}"
        elif result.get("suppressed"):
            event_line = "Not recorded (duplicate within cooldown)"
        elif decision.get("should_record") is False:
            event_line = "Not recorded"
        else:
            event_line = "-"
        image_line = result.get("image_path") or (
            "Not saved" if decision.get("should_record") else "-"
        )
        st.markdown(
            '<div class="sf-card">'
            '<div class="sf-label">Detection Result</div>'
            f'<div style="margin:8px 0 10px 0">{event_type_badge(decision.get("event_type", ""), decision.get("detection_status", ""))}</div>'
            f'<div class="sf-kv"><span>Humans / Animals / Other</span><span>'
            f'{decision.get("human_count", 0)} / {decision.get("animal_count", 0)} / {decision.get("other_count", 0)}</span></div>'
            f'<div class="sf-kv"><span>Objects</span><span>{esc(decision.get("object_class") or "-")}</span></div>'
            f'<div class="sf-kv"><span>Max confidence</span><span>{float(decision.get("confidence", 0.0)) * 100:.0f}%</span></div>'
            f'<div class="sf-kv"><span>Inference time</span><span>{result.get("inference_ms", 0)} ms</span></div>'
            f'<div class="sf-kv"><span>Record</span><span>{esc(event_line)}</span></div>'
            f'<div class="sf-kv"><span>Image file</span><span>{esc(str(image_line))}</span></div>'
            f'<div class="sf-label" style="margin-top:12px">Detected objects</div>{det_rows}'
            '</div>',
            unsafe_allow_html=True,
        )


def flash_message(key: str, message: str, level: str = "info") -> None:
    """Store a one-shot message in session state."""
    st.session_state[key] = (level, message)


def show_flash_message(key: str) -> None:
    data = st.session_state.pop(key, None)
    if not data:
        return
    level, message = data
    if level == "success":
        st.success(message)
    elif level == "warning":
        st.warning(message)
    elif level == "error":
        st.error(message)
    else:
        st.info(message)


# ---------------------------------------------------------------------------
# Backend API helpers (optional; offline local mode stays the default)
# ---------------------------------------------------------------------------
def _backend_enabled(db: Database) -> bool:
    return db.get_bool("use_backend_api", False)


def _get_backend_client(db: Database) -> BackendClient:
    url = str(db.get_setting("backend_api_url", "http://localhost:8000") or "http://localhost:8000")
    key = str(db.get_setting("backend_api_key", "") or "")
    return BackendClient(base_url=url, api_key=key)


def _run_colab_detection(
    image_bytes: bytes,
    *,
    filename: str,
    source: str,
    connect_timeout: float | None = None,
    read_timeout: float | None = None,
    force_save: bool = True,
    play_server_sound: bool = True,
) -> dict[str, Any]:
    """Send image bytes to Google Colab Flask /detect and persist via EventManager.

    Never invokes local PyTorch / YOLO inference.
    """
    try:
        frame = load_image_from_bytes(image_bytes)
    except ImageProcessingError as exc:
        return {"success": False, "error": str(exc)}

    client_kwargs: dict[str, Any] = {}
    if connect_timeout is not None:
        client_kwargs["connect_timeout"] = connect_timeout
    if read_timeout is not None:
        client_kwargs["read_timeout"] = read_timeout
    client = ColabCloudClient(**client_kwargs)
    started = time.perf_counter()
    colab_res = client.detect_image_bytes(image_bytes, filename=filename)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    if not colab_res.get("success"):
        return {
            "success": False,
            "error": colab_res.get("error") or "Google Colab Cloud AI request failed.",
        }

    return get_cloud_event_manager().process_external_detections(
        frame,
        colab_res.get("detections") or [],
        source=source,
        inference_ms=elapsed_ms,
        cloud_count=colab_res.get("count"),
        source_width=colab_res.get("image_width"),
        source_height=colab_res.get("image_height"),
        force_save=force_save,
        trigger_alert=True,
        play_server_sound=play_server_sound,
    )


LIVE_CLOUD_DEFAULT_CAMERA_INDEX = 1
LIVE_CLOUD_DEFAULT_INTERVAL_S = 2.0
LIVE_CLOUD_CONNECT_TIMEOUT_S = 5.0
LIVE_CLOUD_READ_TIMEOUT_S = 20.0
LIVE_CLOUD_MAX_API_ERRORS = 3
LIVE_CLOUD_MAX_CAMERA_ERRORS = 3
LIVE_CLOUD_SOURCE = "Live Monitoring (Colab Cloud AI)"


def _run_colab_frame_detection(
    frame: Any,
    *,
    source: str,
    filename: str = "live_frame.jpg",
    connect_timeout: float = LIVE_CLOUD_CONNECT_TIMEOUT_S,
    read_timeout: float = LIVE_CLOUD_READ_TIMEOUT_S,
    force_save: bool = False,
) -> dict[str, Any]:
    """Encode a BGR frame to JPEG, send to Colab /detect, and persist via EventManager.

    Never invokes local PyTorch / YOLO inference.
    """
    try:
        jpeg_bytes = encode_jpeg(frame, quality=85)
    except ImageProcessingError as exc:
        return {"success": False, "error": f"Could not encode camera frame: {exc}"}

    client = ColabCloudClient(
        connect_timeout=connect_timeout,
        read_timeout=read_timeout,
    )
    started = time.perf_counter()
    colab_res = client.detect_image_bytes(jpeg_bytes, filename=filename)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    if not colab_res.get("success"):
        return {
            "success": False,
            "error": colab_res.get("error") or "Google Colab Cloud AI request failed.",
        }

    return get_cloud_event_manager().process_external_detections(
        frame,
        colab_res.get("detections") or [],
        source=source,
        inference_ms=elapsed_ms,
        cloud_count=colab_res.get("count"),
        source_width=colab_res.get("image_width"),
        source_height=colab_res.get("image_height"),
        force_save=force_save,
        trigger_alert=True,
    )


def _is_fatal_cloud_error(message: str) -> bool:
    """Return True for auth/config errors that should pause cloud polling immediately."""
    lower = (message or "").lower()
    return any(
        token in lower
        for token in (
            "authentication failed",
            "not configured",
            "http 401",
            "http 403",
            "must start with http",
        )
    )


def _format_detection_label(det: dict[str, Any]) -> str:
    """Display Person distinctly from animals and other objects."""
    raw_name = str(det.get("class_name") or det.get("animal") or "?").strip()
    cat = str(det.get("category", "OTHER"))
    if cat == "HUMAN":
        return "Person"
    return raw_name.replace("_", " ").title()


def _render_colab_summary(result: dict[str, Any]) -> None:
    """Display concise class names (distinguishing Person vs animals), confidence and count."""
    detections = result.get("detections") or []
    cloud_count = int(result.get("cloud_count", len(detections)))
    if detections:
        summary_items = ", ".join(
            f"{esc(_format_detection_label(d))} [{esc(str(d.get('category', 'OTHER')))}] "
            f"({float(d.get('confidence', 0.0)) * 100:.0f}%)"
            for d in detections
        )
    else:
        summary_items = "No people, animals or objects detected."
    bbox_note = (
        "Bounding boxes are drawn on the image above/below (scaled from API dimensions when needed)."
        if result.get("has_bboxes")
        else "Bounding boxes were not returned by the Colab API for this response."
    )
    st.markdown(
        '<div class="sf-card accent-cyan">'
        '<div class="sf-label">Google Colab Cloud AI Summary</div>'
        f'<div class="sf-kv"><span>Detection count</span><span class="sf-mono">{cloud_count}</span></div>'
        f'<div class="sf-kv"><span>Detected (confidence)</span><span>{summary_items}</span></div>'
        f'<div class="sf-sub">{esc(bbox_note)}</div>'
        '</div>',
        unsafe_allow_html=True,
    )


def _is_cloud_deployment() -> bool:
    """Return True on Streamlit Cloud or headless Linux servers without webcams.

    Prevents calling OpenCV ``cv2.VideoCapture()`` on remote cloud servers.
    Local Windows desktops always return False so Lenovo Smart Connect and
    built-in laptop webcams keep working normally.
    """
    if os.getenv("STREAMLIT_SHARING_MODE") or os.getenv("IS_STREAMLIT_CLOUD"):
        return True
    if str(Path(__file__).resolve()).startswith("/mount/src/"):
        return True
    if os.getenv("HEADLESS", "").strip().lower() in ("1", "true", "yes"):
        return True
    if sys.platform != "win32":
        try:
            return not any(Path("/dev").glob("video*"))
        except OSError:
            return True
    return False


def _effective_cloud_mode() -> bool:
    """Return True when Cloud AI is active (explicitly selected or auto-defaulted)."""
    mode = st.session_state.get("ai_inference_mode")
    if mode is not None:
        return mode == "colab"
    return is_colab_configured()


# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------
def render_sidebar() -> str:
    db = get_db()
    cloud_mode = _effective_cloud_mode()
    with st.sidebar:
        st.markdown(
            '<div class="sf-brand"><div class="sf-logo">&#127806;</div>'
            '<div><div class="sf-brand-title">SFIDS</div>'
            '<div class="sf-brand-sub">Smart Farm Detection</div></div></div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div style="margin: 10px 0 12px 0">{mode_badge_html()}</div>',
            unsafe_allow_html=True,
        )
        page = st.radio(
            "Navigation", PAGES, label_visibility="collapsed", key="nav_page"
        )
        st.markdown("---")
        sim_mode = db.get_bool("simulation_mode", True)
        use_api = _backend_enabled(db)
        if cloud_mode:
            model_badge = badge("CLOUD AI", "cyan")
            camera_badge = badge("BROWSER", "cyan")
            monitoring_badge = badge("CLOUD", "cyan")
            backend_badge = badge("COLAB", "cyan")
        else:
            mgr = get_manager()
            camera_connected = mgr.camera_connected()
            model_loaded = mgr.event_manager.detector.is_loaded
            monitoring = mgr.is_monitoring()
            model_badge = badge("LOADED", "green") if model_loaded else badge("NOT LOADED", "pink")
            camera_badge = badge("CONNECTED", "green") if camera_connected else badge("OFFLINE", "gray")
            monitoring_badge = badge("ACTIVE", "green") if monitoring else badge("IDLE", "gray")
            backend_badge = badge("API ON", "cyan") if use_api else badge("LOCAL", "green")
        rows = [
            ("Mode", badge("SIMULATION", "amber") if sim_mode else badge("HARDWARE", "cyan")),
            ("Camera", camera_badge),
            ("AI Model", model_badge),
            ("Monitoring", monitoring_badge),
            ("Backend", backend_badge),
        ]
        status_html = "".join(
            f'<div class="sf-kv"><span>{k}</span><span>{v}</span></div>' for k, v in rows
        )
        st.markdown(
            f'<div class="sf-label" style="margin-bottom:4px">System status</div>{status_html}',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="sf-sub" style="margin-top:14px">Offline-first &middot; local AI &middot; SQLite'
            "<br>v1.0 &middot; No cloud services</div>",
            unsafe_allow_html=True,
        )
    return page


# ---------------------------------------------------------------------------
# Page: Dashboard
# ---------------------------------------------------------------------------
def page_dashboard() -> None:
    db = get_db()
    cloud_mode = _effective_cloud_mode()
    try:
        stats = db.get_stats()
        recent = db.get_events(limit=8)
    except DatabaseError as exc:
        st.error(f"Database error: {exc}")
        return

    latest: EventRecord | None = stats["latest_event"]
    if cloud_mode:
        model_loaded = False
        camera_connected = False
        monitoring = False
        mgr = None
    else:
        mgr = get_manager()
        model_loaded = mgr.event_manager.detector.is_loaded
        camera_connected = mgr.camera_connected()
        monitoring = mgr.is_monitoring()

    page_header(
        "Farm Monitoring Dashboard",
        "AI-powered intrusion overview for your agricultural fields.",
        mode_badge_html(),
    )

    render_cards([
        card("Total Intrusion Events", stats["total_intrusions"],
             f'{stats["total_events"]} total records in database', "green"),
        card("Human Detections", stats["total_human"],
             "Persons detected across all events", "pink"),
        card("Animal Detections", stats["total_animal"],
             "Animals detected across all events", "green"),
        card("Unidentified Objects", stats["total_other"],
             "Other objects (vehicles, etc.)", "cyan"),
    ])

    section_title("System Status")
    if cloud_mode:
        status_cards = [
            card("System Status", "OPERATIONAL", "SQLite database ready", "green",
                 value_class="green"),
            card("Camera Connection", "BROWSER",
                 "Use Laptop Browser Camera on the AI Detection page",
                 "cyan", value_class="cyan"),
            card("AI Model", "CLOUD AI",
                 ("Google Colab Cloud AI (credentials configured)"
                  if is_colab_configured()
                  else "Google Colab Cloud AI (secrets missing)"),
                 "cyan", value_class="cyan"),
            card("Monitoring Status", "CLOUD",
                 "Local YOLO detector skipped while Cloud AI mode is active",
                 "cyan", value_class="cyan"),
        ]
    else:
        status_cards = [
            card("System Status", "OPERATIONAL", "SQLite database ready", "green",
                 value_class="green"),
            card("Camera Connection", "CONNECTED" if camera_connected else "DISCONNECTED",
                 ("Laptop webcam stream is active" if camera_connected
                  else f"Device index {db.get_int('camera_index', 0)} - start monitoring to connect"),
                 "green" if camera_connected else "amber",
                 value_class="green" if camera_connected else "amber"),
            card("AI Model", "LOADED" if model_loaded else "NOT LOADED",
                 (f"{mgr.event_manager.detector.model_name} (local weights)" if model_loaded
                  else "Run setup_model.py or load it on the Settings page"),
                 "green" if model_loaded else "pink",
                 value_class="green" if model_loaded else "pink"),
            card("Monitoring Status", "ACTIVE" if monitoring else "IDLE",
                 ("Simulated PIR monitoring is running" if monitoring
                  else "Start monitoring on Live Monitoring or Hardware Simulation"),
                 "green" if monitoring else "cyan",
                 value_class="green" if monitoring else "cyan"),
        ]
    render_cards(status_cards)

    # ---------------------------------------------------------- latest event
    section_title("Latest Detection")
    if latest is None:
        st.markdown(
            '<div class="sf-empty">No detections yet. Start monitoring on the Live Monitoring '
            "page, simulate PIR motion, or upload an image on the AI Detection page.</div>",
            unsafe_allow_html=True,
        )
    else:
        left, right = st.columns([1.1, 1.6], gap="large")
        with left:
            _show_stored_image(latest.image_path, "Latest captured image")
        with right:
            status_badge = event_type_badge(latest.event_type, latest.detection_status)
            st.markdown(
                '<div class="sf-card">'
                f'<div class="sf-label">Event #{latest.event_id}</div>'
                f'<div style="margin:8px 0 10px 0">{status_badge}</div>'
                + _kv_html("Date and time", latest.timestamp)
                + _kv_html("Category", latest.detection_status)
                + _kv_html("Objects", latest.object_class or "-")
                + _kv_html("Confidence", f"{latest.confidence * 100:.0f}%")
                + _kv_html("Object count", latest.object_count)
                + _kv_html("Source", latest.source)
                + '</div>',
                unsafe_allow_html=True,
            )

    # ------------------------------------------------------ recent activity
    section_title("Recent Detection Activity")
    if not recent:
        st.markdown(
            '<div class="sf-empty">No activity recorded yet.</div>',
            unsafe_allow_html=True,
        )
    else:
        rows_html = (
            '<div class="sf-tr sf-th"><div>Timestamp</div><div>Detection</div>'
            "<div>Objects</div><div>Confidence</div><div>Count</div><div>Source</div></div>"
        )
        for ev in recent:
            rows_html += (
                '<div class="sf-tr">'
                f'<div class="sf-mono">{esc(ev.timestamp)}</div>'
                f'<div>{event_type_badge(ev.event_type, ev.detection_status)}</div>'
                f'<div>{esc(ev.object_class or "-")}</div>'
                f'<div class="sf-mono">{ev.confidence * 100:.0f}%</div>'
                f'<div class="sf-mono">{ev.object_count}</div>'
                f'<div>{esc(ev.source or "-")}</div></div>'
            )
        st.markdown(f'<div class="sf-table">{rows_html}</div>', unsafe_allow_html=True)

    # -------------------------------------------------------- latest images
    section_title("Latest Captured Images")
    image_events = [
        ev for ev in db.get_events(limit=60)
        if ev.image_path and resolve_path(ev.image_path).exists()
    ][:6]
    if not image_events:
        st.markdown(
            '<div class="sf-empty">No captured images yet. Captured images appear here with '
            "their classification labels.</div>",
            unsafe_allow_html=True,
        )
        return
    cols = st.columns(3, gap="medium")
    for index, ev in enumerate(image_events):
        with cols[index % 3]:
            try:
                frame = load_image(resolve_path(ev.image_path))
                show_image(bgr_to_rgb(frame))
            except ImageProcessingError:
                st.warning(f"Image missing: {ev.image_path}")
                continue
            st.markdown(
                '<div class="sf-image-meta">'
                f'<span>{event_type_badge(ev.event_type, ev.detection_status)}</span>'
                f'<span>{esc(ev.object_class or "-")}</span></div>'
                f'<div class="sf-sub">{esc(ev.timestamp)} &middot; {ev.confidence * 100:.0f}% confidence</div>',
                unsafe_allow_html=True,
            )


def _kv_html(label: str, value: Any) -> str:
    return (
        f'<div class="sf-kv"><span>{esc(str(label))}</span>'
        f'<span>{esc(str(value))}</span></div>'
    )


def _show_stored_image(image_path: str, caption: str) -> None:
    if not image_path:
        st.markdown(
            '<div class="sf-empty">No image was saved for this event.</div>',
            unsafe_allow_html=True,
        )
        return
    path = resolve_path(image_path)
    if not path.exists():
        st.markdown(
            f'<div class="sf-empty">Image file not found: {esc(image_path)}</div>',
            unsafe_allow_html=True,
        )
        return
    try:
        show_image(bgr_to_rgb(load_image(path)), caption=caption)
    except ImageProcessingError as exc:
        st.warning(f"Could not display image: {exc}")


# ---------------------------------------------------------------------------
# Page: Live Monitoring
# ---------------------------------------------------------------------------
@st.fragment(run_every=0.4)
def live_camera_view() -> None:
    if _effective_cloud_mode() or _is_cloud_deployment():
        st.info(
            "Server-side OpenCV webcam access is disabled in this environment. "
            "Use the browser camera input instead."
        )
        return
    mgr = get_manager()
    if not mgr.is_monitoring():
        st.markdown(
            '<div class="sf-empty">Monitoring is stopped. Click <b>Start Monitoring</b> '
            "to connect the webcam and arm the simulated PIR sensor.</div>",
            unsafe_allow_html=True,
        )
        return
    frame = mgr.get_frame()
    if frame is None:
        error = mgr.camera.status().get("error") if mgr.camera else None
        st.warning(error or "No frame received from the camera.")
        return
    if st.session_state.get("webcam_motion_enabled"):
        result = mgr.check_webcam_motion(frame)
        if result is not None:
            push_result(result, "live_result")
            rerun_app()
    show_image(bgr_to_rgb(frame), caption="Live webcam feed (laptop camera)")


def _render_live_cloud_detection_details(result: dict[str, Any]) -> None:
    """Compact live detection readout (avoids duplicating the live camera frame)."""
    decision = result.get("decision") or {}
    detections = result.get("detections") or []
    cloud_count = int(result.get("cloud_count", len(detections)))
    alert = result.get("alert")
    if alert:
        render_alert_box(alert)
    if result.get("suppressed"):
        st.caption(
            "Duplicate event suppressed by cooldown. "
            + str(decision.get("reason", ""))
        )

    det_rows = ""
    for det in detections:
        cat = str(det.get("category", "OTHER"))
        color = CATEGORY_COLORS_HEX.get(cat, "#66d9ef")
        det_rows += (
            f'<div class="sf-det-row">'
            f'<span style="font-weight:600">{esc(_format_detection_label(det))}</span>'
            f'{badge(cat, category_badge_class(cat))}'
            f'<span class="sf-mono" style="color:{color}">'
            f'{float(det.get("confidence", 0.0)) * 100:.0f}%</span></div>'
        )
    if not det_rows:
        det_rows = '<div class="sf-sub">No people, animals or objects detected in the latest frame.</div>'

    if result.get("event_id"):
        ev = result.get("event") or {}
        record_text = f"Event #{result['event_id']} at {ev.get('timestamp', '')}"
    elif result.get("suppressed"):
        record_text = "Suppressed (cooldown active)"
    else:
        record_text = "Not recorded"

    bbox_note = (
        "Bounding boxes overlaid on the live feed (Person in pink, animals in green, other in cyan)."
        if result.get("has_bboxes")
        else "Bounding boxes were not returned by the Colab API for this frame."
    )
    st.markdown(
        '<div class="sf-card accent-cyan">'
        '<div class="sf-label">Latest Cloud AI Detection</div>'
        f'<div style="margin:8px 0 10px 0">{event_type_badge(decision.get("event_type", ""), decision.get("detection_status", ""))}</div>'
        f'<div class="sf-kv"><span>Detection count</span><span class="sf-mono">{cloud_count}</span></div>'
        f'<div class="sf-kv"><span>Inference time</span><span class="sf-mono">{result.get("inference_ms", 0)} ms</span></div>'
        f'<div class="sf-kv"><span>History record</span><span>{esc(record_text)}</span></div>'
        f'<div class="sf-label" style="margin-top:10px">Detected objects</div>{det_rows}'
        f'<div class="sf-sub" style="margin-top:6px">{esc(bbox_note)}</div>'
        '</div>',
        unsafe_allow_html=True,
    )


@st.fragment(run_every=1.0)
def live_cloud_camera_view() -> None:
    if not _effective_cloud_mode():
        return
    mgr = get_cloud_manager()
    if not mgr.is_monitoring():
        st.markdown(
            '<div class="sf-empty">Monitoring is stopped. Select your Windows camera index '
            "(Lenovo Smart Connect is often <b>1</b> or <b>2</b>) and click "
            "<b>Start Monitoring</b>.</div>",
            unsafe_allow_html=True,
        )
        return

    frame = mgr.get_frame()
    if frame is None:
        cam_errors = int(st.session_state.get("live_cloud_camera_errors", 0)) + 1
        st.session_state["live_cloud_camera_errors"] = cam_errors
        error = mgr.camera.status().get("error") if mgr.camera else None
        st.warning(
            (error or "No frame received from the camera.")
            + f" ({cam_errors}/{LIVE_CLOUD_MAX_CAMERA_ERRORS})"
        )
        if cam_errors >= LIVE_CLOUD_MAX_CAMERA_ERRORS:
            mgr.stop_monitoring()
            st.session_state["live_cloud_camera_errors"] = 0
            flash_message(
                "live_message",
                "Camera disconnected or stopped returning frames. Monitoring stopped and camera released.",
                "error",
            )
            rerun_app()
        return

    st.session_state["live_cloud_camera_errors"] = 0
    cam_index = mgr.camera.device_index if mgr.camera is not None else "?"
    left, right = st.columns([1.35, 1], gap="large")

    paused = bool(st.session_state.get("live_cloud_paused", False))
    last_error = st.session_state.get("live_cloud_last_error")
    err_count = int(st.session_state.get("live_cloud_error_count", 0))

    if not paused and is_colab_configured():
        interval_s = max(
            1.0,
            float(st.session_state.get("live_cloud_interval", LIVE_CLOUD_DEFAULT_INTERVAL_S)),
        )
        now = time.monotonic()
        last_sent = float(st.session_state.get("live_cloud_last_sent_at", 0.0))
        if now - last_sent >= interval_s:
            # Record timestamp before the request to prevent duplicate sends on reruns.
            st.session_state["live_cloud_last_sent_at"] = now
            with st.spinner("Sending live frame to Google Colab Cloud AI..."):
                result = _run_colab_frame_detection(
                    frame,
                    source=LIVE_CLOUD_SOURCE,
                    connect_timeout=LIVE_CLOUD_CONNECT_TIMEOUT_S,
                    read_timeout=LIVE_CLOUD_READ_TIMEOUT_S,
                    force_save=False,
                )
            if result.get("success"):
                st.session_state["live_cloud_error_count"] = 0
                st.session_state["live_cloud_last_error"] = None
                st.session_state["live_cloud_last_check"] = datetime.now().strftime("%H:%M:%S")
                push_result(result, "live_result")
            else:
                err_count += 1
                err_msg = str(result.get("error") or "Cloud detection failed.")
                st.session_state["live_cloud_error_count"] = err_count
                st.session_state["live_cloud_last_error"] = err_msg
                last_error = err_msg
                if _is_fatal_cloud_error(err_msg) or err_count >= LIVE_CLOUD_MAX_API_ERRORS:
                    st.session_state["live_cloud_paused"] = True
                    paused = True
                    flash_message(
                        "live_message",
                        f"Cloud AI monitoring paused after {err_count} error(s): {err_msg}",
                        "error",
                    )
                    rerun_app()

    last_result = st.session_state.get("live_result")
    with left:
        if last_result and last_result.get("success") and last_result.get("has_bboxes"):
            display_frame = draw_detections(
                frame,
                last_result.get("detections") or [],
                source_width=last_result.get("image_width"),
                source_height=last_result.get("image_height"),
            )
            caption = f"Live camera feed with bounding boxes (Windows device index {cam_index})"
        else:
            display_frame = frame
            caption = f"Live camera feed (Windows device index {cam_index})"
        show_image(bgr_to_rgb(display_frame), caption=caption)

    with right:
        last_check = st.session_state.get("live_cloud_last_check") or "-"
        cooldown_left = mgr.event_manager.decision_engine.cooldown_remaining()
        status_badge = (
            badge("Paused (API error)", "red")
            if paused
            else (badge("Colab active", "green") if is_colab_configured() else badge("Secrets missing", "amber"))
        )
        st.markdown(
            '<div class="sf-badge-row" style="margin-bottom:8px">'
            + status_badge
            + badge(f"Last check: {last_check}", "cyan")
            + badge(f"Cooldown: {cooldown_left:.0f}s", "amber")
            + (badge(f"Errors: {err_count}/{LIVE_CLOUD_MAX_API_ERRORS}", "red") if err_count else "")
            + '</div>',
            unsafe_allow_html=True,
        )
        if paused and last_error:
            st.error(
                f"Cloud AI calls are paused: {last_error} "
                "Click Resume Cloud AI or Stop/Start Monitoring to retry."
            )
        elif last_error:
            st.warning(f"Latest Cloud AI error ({err_count}/{LIVE_CLOUD_MAX_API_ERRORS}): {last_error}")

        if last_result and last_result.get("success"):
            _render_live_cloud_detection_details(last_result)
        else:
            st.markdown(
                '<div class="sf-empty">Waiting for the first Google Colab Cloud AI response...</div>',
                unsafe_allow_html=True,
            )


def _page_live_monitoring_browser_camera(db: Database, *, use_colab: bool) -> None:
    """Browser-based Live Monitoring using st.camera_input() (zero cv2.VideoCapture)."""
    colab_ready = is_colab_configured() if use_colab else False
    header_badges = mode_badge_html() + badge("Browser Camera", "cyan")
    if use_colab:
        header_badges += badge("Google Colab Cloud AI", "cyan") + (
            badge("API configured", "green") if colab_ready else badge("Secrets missing", "amber")
        )

    page_header(
        "Live Monitoring",
        "Capture frames from your browser camera for detection — no server-side OpenCV webcam is accessed.",
        header_badges,
    )

    if use_colab and not colab_ready:
        st.warning(
            "Google Colab Cloud AI is not configured yet. Add COLAB_API_URL and COLAB_API_KEY "
            "to Streamlit secrets or environment variables before analyzing captures."
        )
    else:
        mode_note = (
            "Each captured photo is sent automatically to your Google Colab "
            '<span class="sf-mono">/detect</span> endpoint using your secret API key '
            "(once per capture, without re-sending on reruns). Bounding boxes, confidence "
            "scores, Person vs. animal labels, alerts and history are all preserved. "
            "Local PyTorch / YOLO is never initialized."
            if use_colab
            else "Capture a photo from your browser camera and click <b>Analyze Camera Photo</b> "
            "to run local AI detection."
        )
        st.markdown(
            f'<div class="sf-mode-banner hardware"><b>BROWSER CAMERA MODE</b> &nbsp;|&nbsp; '
            f"{mode_note}</div>",
            unsafe_allow_html=True,
        )

    show_flash_message("live_message")

    camera_photo = None
    try:
        camera_photo = st.camera_input(
            "Take a photo with your browser camera",
            key="live_browser_camera_input",
        )
    except Exception as exc:
        st.error(
            f"Browser camera is unavailable: {exc}. "
            "Allow camera permissions in your browser or use AI Detection → Upload Image."
        )

    photo_bytes: bytes = b""
    photo_hash = ""
    camera_ready = False
    if camera_photo is not None:
        try:
            photo_bytes = camera_photo.getvalue()
            if not photo_bytes:
                st.warning("The captured photo is empty. Please take another photo.")
            else:
                preview_frame = load_image_from_bytes(photo_bytes)
                show_image(
                    bgr_to_rgb(preview_frame),
                    caption="Captured browser camera photo (ready to analyze)",
                )
                photo_hash = hashlib.sha256(photo_bytes).hexdigest()
                camera_ready = True
        except ImageProcessingError as exc:
            st.warning(f"Could not read the captured camera photo: {exc}")
        except Exception as exc:
            st.warning(f"Could not load the captured camera photo: {exc}")
    else:
        st.session_state.pop("live_browser_last_photo_hash", None)
        st.info(
            "Allow browser camera access when prompted and click **Take Photo**. "
            "On Streamlit Cloud, your browser accesses your webcam securely without OpenCV."
        )

    controls = st.columns([1.3, 1, 2.7], gap="small")
    with controls[0]:
        btn_label = "Re-analyze with Colab" if use_colab else "Analyze Camera Photo"
        analyze_clicked = st.button(
            btn_label,
            type="primary",
            key="live_browser_analyze",
            disabled=not camera_ready or (use_colab and not colab_ready),
            width="stretch",
        )
    with controls[1]:
        clear_clicked = st.button(
            "Clear Result",
            key="live_browser_clear",
            width="stretch",
        )

    if clear_clicked:
        st.session_state.pop("live_result", None)
        st.session_state.pop("live_message", None)
        rerun_app()

    auto_send = (
        use_colab
        and colab_ready
        and camera_ready
        and st.session_state.get("live_browser_last_photo_hash") != photo_hash
    )
    if analyze_clicked or auto_send:
        if not photo_bytes:
            flash_message(
                "live_message",
                "No camera photo to analyze. Please capture a photo first.",
                "warning",
            )
            rerun_app()
        if use_colab:
            st.session_state["live_browser_last_photo_hash"] = photo_hash
            with st.spinner("Sending browser camera photo to Google Colab Cloud AI..."):
                result = _run_colab_detection(
                    photo_bytes,
                    filename=getattr(camera_photo, "name", None) or "browser_live.jpg",
                    source=LIVE_CLOUD_SOURCE,
                )
        else:
            mgr = get_manager()
            with st.spinner("Running local AI detection on browser camera photo..."):
                result = mgr.event_manager.process_image_bytes(
                    photo_bytes,
                    source="Laptop Browser Camera",
                    force_save=True,
                    trigger_alert=True,
                )
        if result.get("success"):
            push_result(result, "live_result")
            flash_message("live_message", "Browser camera analysis complete.", "success")
        else:
            st.session_state.pop("live_result", None)
            flash_message(
                "live_message",
                result.get("error") or "Browser camera analysis failed.",
                "error",
            )
        rerun_app()

    result = st.session_state.get("live_result")
    if result:
        section_title("Last Detection Result")
        if result.get("via_colab"):
            _render_colab_summary(result)
        render_result_block(result)


LIVE_AUTO_DEFAULT_INTERVAL_S = 2.5
LIVE_AUTO_MAX_FRAME_BYTES = 5 * 1024 * 1024


@st.cache_resource(show_spinner=False)
def _get_auto_camera_component():
    """Lazily declare the custom bidirectional browser-camera component."""
    import streamlit.components.v1 as components

    comp_dir = BASE_DIR / "components" / "auto_camera"
    return components.declare_component("auto_browser_camera", path=str(comp_dir))


def _decode_camera_data_url(
    data_url: Any,
    *,
    max_bytes: int = LIVE_AUTO_MAX_FRAME_BYTES,
) -> bytes | None:
    """Safely decode a ``data:image/...;base64,...`` payload from the browser camera."""
    if not isinstance(data_url, str) or not data_url.startswith("data:image/"):
        return None
    if ";base64," not in data_url:
        return None
    _, b64_part = data_url.split(";base64,", 1)
    if not b64_part:
        return None
    try:
        raw = base64.b64decode(b64_part, validate=True)
    except (ValueError, base64.binascii.Error):
        return None
    if not raw or len(raw) > max_bytes:
        return None
    return raw


def _sanitize_overlay_detections(result: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Extract only safe box/label geometry for browser overlay rendering."""
    if not result or not result.get("success"):
        return []
    src_w = result.get("image_width")
    src_h = result.get("image_height")
    overlay: list[dict[str, Any]] = []
    for det in result.get("detections") or []:
        if not isinstance(det, dict) or not det.get("bbox"):
            continue
        overlay.append(
            {
                "class_name": str(det.get("class_name") or ""),
                "category": str(det.get("category") or "OTHER"),
                "confidence": float(det.get("confidence", 0.0)),
                "bbox": det.get("bbox"),
                "image_width": det.get("image_width") or src_w,
                "image_height": det.get("image_height") or src_h,
            }
        )
    return overlay


def _reset_auto_cam_state(*, bump_session: bool = False) -> None:
    """Clear per-frame deduplication and pause counters for auto browser camera."""
    st.session_state["auto_cam_last_processed_id"] = 0
    st.session_state["auto_cam_last_ack_id"] = 0
    st.session_state["auto_cam_last_photo_hash"] = ""
    st.session_state["auto_cam_last_status_event_id"] = 0
    st.session_state["auto_cam_error_count"] = 0
    st.session_state["auto_cam_last_error"] = None
    st.session_state["auto_cam_paused"] = False
    st.session_state["auto_cam_capture_count"] = 0
    st.session_state["auto_cam_processed_count"] = 0
    st.session_state["auto_cam_skipped_count"] = 0
    st.session_state["auto_cam_last_success_summary"] = "-"
    st.session_state["auto_cam_proc_state"] = "idle"
    if bump_session:
        st.session_state["auto_cam_session_id"] = (
            int(st.session_state.get("auto_cam_session_id", 0)) + 1
        )


def _format_result_summary(result: dict[str, Any]) -> str:
    """Build a short human-readable summary for the latest successful cloud detection."""
    detections = result.get("detections") or []
    if not detections:
        return "0 detections"
    parts = [
        f"{_format_detection_label(d)} ({float(d.get('confidence', 0.0)) * 100:.0f}%)"
        for d in detections[:4]
    ]
    extra = len(detections) - len(parts)
    if extra > 0:
        parts.append(f"+{extra} more")
    return ", ".join(parts)


def _process_auto_camera_payload(
    payload: Any,
    state: Any,
    *,
    running: bool,
    colab_ready: bool,
    detect_fn: Any | None = None,
    now_str: str | None = None,
) -> dict[str, Any]:
    """Process one bidirectional browser-camera payload safely and deterministically.

    Guarantees:
    * Every newly captured ``frame_id`` is acknowledged in ``auto_cam_last_ack_id``
      AFTER processing finishes (including zero detections, recoverable API errors,
      paused/invalid frames, and unexpected exceptions).
    * Duplicate ``frame_id``s are ignored without re-calling Colab.
    * Identical SHA-256 frames are skipped only against the last *successful* frame,
      so a transient API error allows the next frame to retry cleanly.
    """
    outcome: dict[str, Any] = {
        "needs_rerun": False,
        "action": "none",
        "pause_message": None,
        "result": None,
    }
    if not isinstance(payload, dict):
        return outcome

    msg_type = payload.get("type")
    if msg_type == "status":
        try:
            ev_id = int(payload.get("event_id", 0))
        except (TypeError, ValueError):
            return outcome
        last_ev_id = int(state.get("auto_cam_last_status_event_id", 0))
        if ev_id > last_ev_id:
            state["auto_cam_last_status_event_id"] = ev_id
            new_status = str(payload.get("status", "stopped"))
            new_error = str(payload.get("error", "") or "")
            state["auto_cam_status"] = new_status
            state["auto_cam_status_error"] = new_error
            if new_status == "error" and running:
                state["auto_cam_running"] = False
                state["auto_cam_proc_state"] = "error"
            elif new_status == "stopped":
                state["auto_cam_proc_state"] = "idle"
            outcome["needs_rerun"] = True
            outcome["action"] = "status"
        return outcome

    if msg_type != "frame" or not running:
        return outcome

    try:
        frame_id = int(payload.get("frame_id", 0))
    except (TypeError, ValueError):
        return outcome
    if frame_id <= 0:
        return outcome

    last_proc_id = int(state.get("auto_cam_last_processed_id", 0))
    if frame_id <= last_proc_id:
        return outcome

    state["auto_cam_last_processed_id"] = frame_id
    state["auto_cam_capture_count"] = int(state.get("auto_cam_capture_count", 0)) + 1
    paused = bool(state.get("auto_cam_paused", False))
    runner = detect_fn or _run_colab_detection

    try:
        jpeg_bytes = _decode_camera_data_url(payload.get("data_url"))
        if not jpeg_bytes:
            state["auto_cam_skipped_count"] = int(state.get("auto_cam_skipped_count", 0)) + 1
            state["auto_cam_proc_state"] = "waiting"
            outcome["action"] = "skipped_invalid"
            return outcome

        photo_hash = hashlib.sha256(jpeg_bytes).hexdigest()
        if paused or not colab_ready:
            state["auto_cam_skipped_count"] = int(state.get("auto_cam_skipped_count", 0)) + 1
            state["auto_cam_proc_state"] = "paused" if paused else "waiting"
            outcome["action"] = "skipped_paused"
            return outcome

        if photo_hash == state.get("auto_cam_last_photo_hash"):
            state["auto_cam_skipped_count"] = int(state.get("auto_cam_skipped_count", 0)) + 1
            state["auto_cam_proc_state"] = "waiting"
            outcome["action"] = "skipped_duplicate"
            return outcome

        state["auto_cam_proc_state"] = "processing"
        try:
            result = runner(
                jpeg_bytes,
                filename=f"browser_auto_{frame_id}.jpg",
                source=LIVE_CLOUD_SOURCE,
                connect_timeout=LIVE_CLOUD_CONNECT_TIMEOUT_S,
                read_timeout=LIVE_CLOUD_READ_TIMEOUT_S,
                force_save=False,
            )
        except Exception as exc:
            result = {"success": False, "error": f"Cloud detection failed: {exc}"}

        if not isinstance(result, dict):
            result = {"success": False, "error": "Unexpected cloud detection response."}

        outcome["result"] = result
        state["auto_cam_processed_count"] = int(state.get("auto_cam_processed_count", 0)) + 1
        ts = now_str or datetime.now().strftime("%H:%M:%S")
        if result.get("success"):
            state["auto_cam_last_photo_hash"] = photo_hash
            state["auto_cam_error_count"] = 0
            state["auto_cam_last_error"] = None
            state["auto_cam_last_check"] = ts
            state["auto_cam_last_success_summary"] = f"{ts} · {_format_result_summary(result)}"
            state["auto_cam_proc_state"] = "waiting"
            outcome["action"] = "processed_ok"
        else:
            api_err_count = int(state.get("auto_cam_error_count", 0)) + 1
            err_msg = str(result.get("error") or "Cloud detection failed.")
            state["auto_cam_error_count"] = api_err_count
            state["auto_cam_last_error"] = err_msg
            if _is_fatal_cloud_error(err_msg) or api_err_count >= LIVE_CLOUD_MAX_API_ERRORS:
                state["auto_cam_paused"] = True
                state["auto_cam_proc_state"] = "paused"
                outcome["pause_message"] = (
                    f"Cloud AI monitoring paused after {api_err_count} error(s): {err_msg}"
                )
            else:
                state["auto_cam_proc_state"] = "error"
            outcome["action"] = "processed_error"
        return outcome
    finally:
        # Always acknowledge AFTER processing completes so JS never gets stuck inFlight.
        state["auto_cam_last_ack_id"] = frame_id
        outcome["needs_rerun"] = True


def _render_alert_history(db: Database, limit: int = 10) -> None:
    """Display recent living-being intrusion alerts from existing SQLite detection_events."""
    section_title("Recent Alerts History")
    try:
        alerts = db.get_events(category="intrusion", limit=limit)
    except DatabaseError as exc:
        st.error(f"Could not read alert history: {exc}")
        return
    if not alerts:
        st.markdown(
            '<div class="sf-empty">No animal or human intrusion alerts recorded yet.</div>',
            unsafe_allow_html=True,
        )
        return
    rows_html = (
        '<div class="sf-tr sf-th"><div>Date &amp; time</div><div>Alert</div>'
        "<div>Object(s)</div><div>Confidence</div><div>Severity</div><div>Source</div></div>"
    )
    for ev in alerts:
        severity = "HIGH" if ev.event_type in ("HUMAN_INTRUSION", "MIXED_INTRUSION") else "MEDIUM"
        sev_color = "pink" if severity == "HIGH" else "amber"
        rows_html += (
            '<div class="sf-tr">'
            f'<div class="sf-mono">{esc(ev.timestamp)}</div>'
            f'<div>{event_type_badge(ev.event_type, ev.detection_status)}</div>'
            f'<div>{esc(ev.object_class or "-")} (x{ev.object_count})</div>'
            f'<div class="sf-mono">{ev.confidence * 100:.0f}%</div>'
            f'<div>{badge(severity, sev_color)}</div>'
            f'<div>{esc(ev.source or "-")}</div></div>'
        )
    st.markdown(f'<div class="sf-table">{rows_html}</div>', unsafe_allow_html=True)


def _page_live_monitoring_auto_browser(db: Database) -> None:
    """Automatic repeated browser-camera detection for Streamlit Cloud + Colab AI."""
    colab_ready = is_colab_configured()
    running = bool(st.session_state.get("auto_cam_running", False))
    paused = bool(st.session_state.get("auto_cam_paused", False))
    cam_status = str(st.session_state.get("auto_cam_status", "stopped"))
    cam_error = str(st.session_state.get("auto_cam_status_error", "") or "")
    api_err_count = int(st.session_state.get("auto_cam_error_count", 0))
    api_last_error = str(st.session_state.get("auto_cam_last_error", "") or "")
    last_check = st.session_state.get("auto_cam_last_check") or "-"

    page_header(
        "Live Monitoring",
        "Automatically stream frames from your browser camera to Google Colab Cloud AI.",
        mode_badge_html()
        + badge("Google Colab Cloud AI", "cyan")
        + (badge("Auto detection active", "green") if running else badge("Stopped", "gray"))
        + (badge("Cloud paused", "red") if running and paused else ""),
    )

    if not colab_ready:
        st.warning(
            "Google Colab Cloud AI is not configured yet. Add COLAB_API_URL and COLAB_API_KEY "
            "to Streamlit secrets or environment variables before starting automatic detection."
        )
    else:
        st.markdown(
            '<div class="sf-mode-banner hardware"><b>AUTOMATIC BROWSER CAMERA MONITORING</b> '
            "&nbsp;|&nbsp; After you grant camera permission, frames are captured automatically "
            'every 2–3 seconds and sent sequentially to Colab <span class="sf-mono">/detect</span> '
            "from the server. Your API key is never sent to the browser. OpenCV "
            '<span class="sf-mono">VideoCapture</span> and local PyTorch are never used.</div>',
            unsafe_allow_html=True,
        )

    show_flash_message("live_message")

    if "auto_cam_interval" not in st.session_state:
        st.session_state["auto_cam_interval"] = LIVE_AUTO_DEFAULT_INTERVAL_S
    if "auto_cam_facing" not in st.session_state:
        st.session_state["auto_cam_facing"] = "environment"

    cfg_cols = st.columns([1.2, 1.3, 2.0], gap="medium")
    with cfg_cols[0]:
        interval_s = st.slider(
            "Capture Interval (seconds)",
            min_value=2.0,
            max_value=10.0,
            step=0.5,
            key="auto_cam_interval",
            help="Wait time between sequential frames sent to Google Colab Cloud AI.",
        )
    with cfg_cols[1]:
        facing_mode = st.selectbox(
            "Preferred Browser Camera",
            ["environment", "user"],
            format_func=lambda v: "Back camera (phone / rear)" if v == "environment" else "Front camera (laptop / selfie)",
            key="auto_cam_facing",
            help="Falls back automatically if the selected facing mode is unavailable.",
        )
    with cfg_cols[2]:
        st.markdown(
            '<div class="sf-sub" style="margin-top:24px">'
            "Frames are processed <b>strictly one at a time</b> — the next frame waits until "
            "the previous Colab request completes. Duplicates inside the cooldown period are "
            "suppressed in Detection History.</div>",
            unsafe_allow_html=True,
        )

    controls = st.columns([1.45, 1.45, 1.05, 1.05], gap="small")
    with controls[0]:
        start_clicked = st.button(
            "Start Automatic Detection",
            type="primary",
            key="auto_cam_start",
            disabled=running or not colab_ready,
            width="stretch",
        )
    with controls[1]:
        stop_clicked = st.button(
            "Stop Automatic Detection",
            key="auto_cam_stop",
            disabled=not running,
            width="stretch",
        )
    with controls[2]:
        resume_clicked = st.button(
            "Resume Cloud AI",
            key="auto_cam_resume",
            disabled=not (running and paused),
            width="stretch",
        )
    with controls[3]:
        clear_clicked = st.button(
            "Clear Result",
            key="auto_cam_clear",
            width="stretch",
        )

    if start_clicked:
        _reset_auto_cam_state(bump_session=True)
        st.session_state["auto_cam_running"] = True
        st.session_state["auto_cam_status"] = "requesting"
        st.session_state["auto_cam_status_error"] = ""
        flash_message(
            "live_message",
            "Automatic detection started. Allow camera permission in your browser if prompted.",
            "info",
        )
        rerun_app()

    if stop_clicked:
        st.session_state["auto_cam_running"] = False
        st.session_state["auto_cam_status"] = "stopped"
        st.session_state["auto_cam_status_error"] = ""
        _reset_auto_cam_state(bump_session=False)
        flash_message("live_message", "Automatic detection stopped. Browser camera released.", "info")
        rerun_app()

    if resume_clicked:
        st.session_state["auto_cam_paused"] = False
        st.session_state["auto_cam_error_count"] = 0
        st.session_state["auto_cam_last_error"] = None
        flash_message("live_message", "Cloud AI detection resumed.", "info")
        rerun_app()

    if clear_clicked:
        st.session_state.pop("live_result", None)
        st.session_state["auto_cam_last_error"] = None
        rerun_app()

    cooldown_left = get_cloud_event_manager().decision_engine.cooldown_remaining()
    capture_count = int(st.session_state.get("auto_cam_capture_count", 0))
    processed_count = int(st.session_state.get("auto_cam_processed_count", 0))
    skipped_count = int(st.session_state.get("auto_cam_skipped_count", 0))
    proc_state = str(st.session_state.get("auto_cam_proc_state", "idle"))
    last_success_summary = str(st.session_state.get("auto_cam_last_success_summary", "-"))
    cam_badge_color = {
        "active": "green",
        "requesting": "amber",
        "error": "red",
    }.get(cam_status, "gray")
    proc_badge_color = {
        "processing": "amber",
        "waiting": "green",
        "paused": "red",
        "error": "red",
    }.get(proc_state, "gray")
    st.markdown(
        '<div class="sf-badge-row" style="margin: 4px 0 10px 0">'
        + badge(f"Camera: {cam_status}", cam_badge_color)
        + badge(f"State: {proc_state}", proc_badge_color)
        + (badge("Colab paused", "red") if paused else (badge("Colab ready", "green") if colab_ready else badge("Secrets missing", "amber")))
        + badge(f"Captured: {capture_count}", "cyan")
        + badge(f"Processed: {processed_count}", "green")
        + (badge(f"Skipped: {skipped_count}", "gray") if skipped_count else "")
        + badge(f"Last check: {last_check}", "cyan")
        + badge(f"Cooldown: {cooldown_left:.0f}s", "amber")
        + (badge(f"API errors: {api_err_count}/{LIVE_CLOUD_MAX_API_ERRORS}", "red") if api_err_count else "")
        + '</div>'
        + f'<div class="sf-sub" style="margin:0 0 10px 0">Last successful detection: <b>{esc(last_success_summary)}</b></div>',
        unsafe_allow_html=True,
    )

    if cam_error:
        st.error(cam_error)
    if paused and api_last_error:
        st.error(
            f"Cloud AI detection paused after API error(s): {api_last_error} "
            "Click Resume Cloud AI or Stop/Start Automatic Detection to retry."
        )
    elif api_last_error:
        st.warning(f"Latest Cloud AI error ({api_err_count}/{LIVE_CLOUD_MAX_API_ERRORS}): {api_last_error}")

    last_result = st.session_state.get("live_result")
    overlay_dets = _sanitize_overlay_detections(last_result) if running else []
    session_id = int(st.session_state.get("auto_cam_session_id", 0))
    last_ack_id = int(st.session_state.get("auto_cam_last_ack_id", 0))
    last_status_ev_id = int(st.session_state.get("auto_cam_last_status_event_id", 0))
    alert_enabled = db.get_bool("alert_sound", True)
    alert_muted = db.get_bool("alert_muted", False)
    alert_sound_name = resolve_sound_name(db.get_setting("alert_sound_name", DEFAULT_ALERT_SOUND))
    alert_volume = max(0, min(100, int(round(db.get_float("alert_volume", 70.0)))))
    alert_event_id = int(st.session_state.get("auto_cam_alert_event_id", 0))
    server_sound_played = bool(st.session_state.get("auto_cam_server_sound_played", False))

    left, right = st.columns([1.35, 1], gap="large")
    payload = None
    with left:
        try:
            auto_cam = _get_auto_camera_component()
            payload = auto_cam(
                active=running,
                interval_ms=int(round(float(interval_s) * 1000)),
                last_ack_id=last_ack_id,
                last_status_event_id=last_status_ev_id,
                current_status=cam_status,
                current_status_error=cam_error,
                jpeg_quality=0.78,
                max_width=640,
                facing_mode=facing_mode,
                detections=overlay_dets,
                alert_event_id=alert_event_id,
                alert_enabled=alert_enabled,
                alert_muted=alert_muted,
                alert_sound_name=alert_sound_name,
                alert_volume=alert_volume,
                server_sound_played=server_sound_played,
                key=f"live_auto_cam_{session_id}",
                default=None,
            )
        except Exception as exc:
            st.error(
                f"Automatic browser camera component could not load: {exc}. "
                "You can still capture single photos on AI Detection → Laptop Camera (Browser)."
            )

    def _detect_with_browser_audio(
        image_bytes: bytes,
        *,
        filename: str,
        source: str,
        connect_timeout: float,
        read_timeout: float,
        force_save: bool,
    ) -> dict[str, Any]:
        # Disable winsound in auto-browser mode so Windows never double-plays
        # alongside Web Audio API playback inside the browser component.
        return _run_colab_detection(
            image_bytes,
            filename=filename,
            source=source,
            connect_timeout=connect_timeout,
            read_timeout=read_timeout,
            force_save=force_save,
            play_server_sound=False,
        )

    # Process component messages (strictly sequential, deduplicated, always acked).
    if isinstance(payload, dict):
        is_frame = payload.get("type") == "frame" and running
        if is_frame:
            with st.spinner("Analyzing live browser frame with Google Colab Cloud AI..."):
                outcome = _process_auto_camera_payload(
                    payload,
                    st.session_state,
                    running=running,
                    colab_ready=colab_ready,
                    detect_fn=_detect_with_browser_audio,
                )
        else:
            outcome = _process_auto_camera_payload(
                payload,
                st.session_state,
                running=running,
                colab_ready=colab_ready,
                detect_fn=_detect_with_browser_audio,
            )
        if outcome.get("action") == "processed_ok" and outcome.get("result"):
            push_result(outcome["result"], "live_result")
        if outcome.get("pause_message"):
            flash_message("live_message", outcome["pause_message"], "error")
        if outcome.get("needs_rerun"):
            rerun_app()

    with right:
        if last_result and last_result.get("success"):
            _render_live_cloud_detection_details(last_result)
        else:
            st.markdown(
                '<div class="sf-empty">Waiting for the first automatic Google Colab Cloud AI '
                "detection result...</div>",
                unsafe_allow_html=True,
            )

    if last_result and last_result.get("success"):
        section_title("Latest Captured Frame & Result")
        render_result_block(last_result)

    _render_alert_history(db, limit=10)


def _page_live_monitoring_cloud(db: Database) -> None:
    """Cloud AI Live Monitoring (automatic browser camera on cloud; Windows webcam locally)."""
    if _is_cloud_deployment():
        _page_live_monitoring_auto_browser(db)
        return
    mgr = get_cloud_manager()
    monitoring = mgr.is_monitoring()
    colab_ready = is_colab_configured()
    paused = bool(st.session_state.get("live_cloud_paused", False))

    page_header(
        "Live Monitoring",
        "Continuously monitor a Windows webcam (e.g. Lenovo Smart Connect) with Google Colab Cloud AI.",
        mode_badge_html()
        + badge("Google Colab Cloud AI", "cyan")
        + (badge("Monitoring active", "green") if monitoring else badge("Monitoring stopped", "gray"))
        + (badge("Cloud paused", "red") if paused and monitoring else ""),
    )

    if not colab_ready:
        st.warning(
            "Google Colab Cloud AI is not configured yet. Add COLAB_API_URL and COLAB_API_KEY "
            "to .streamlit/secrets.toml or environment variables before starting cloud detection."
        )
    else:
        st.markdown(
            '<div class="sf-mode-banner hardware"><b>CLOUD AI LIVE MONITORING</b> &nbsp;|&nbsp; '
            "Frames are captured from your selected Windows webcam (such as Lenovo Smart Connect) "
            'and sent to your Colab <span class="sf-mono">/detect</span> endpoint at the configured '
            "interval. Local PyTorch / YOLO is never initialized. Duplicate events inside the "
            "cooldown period are suppressed automatically.</div>",
            unsafe_allow_html=True,
        )

    show_flash_message("live_message")

    if "live_cloud_camera_index" not in st.session_state:
        st.session_state["live_cloud_camera_index"] = LIVE_CLOUD_DEFAULT_CAMERA_INDEX
    if "live_cloud_interval" not in st.session_state:
        st.session_state["live_cloud_interval"] = LIVE_CLOUD_DEFAULT_INTERVAL_S

    cfg_cols = st.columns([1.1, 1.1, 2.2], gap="medium")
    with cfg_cols[0]:
        selected_index = st.number_input(
            "Camera Device Index",
            min_value=0,
            max_value=10,
            step=1,
            key="live_cloud_camera_index",
            help="0 is usually the built-in laptop webcam; Lenovo Smart Connect is often 1 or 2.",
        )
    with cfg_cols[1]:
        st.number_input(
            "Cloud Detection Interval (seconds)",
            min_value=1.0,
            max_value=30.0,
            step=0.5,
            key="live_cloud_interval",
            help="Minimum time between consecutive frames sent to Google Colab Cloud AI.",
        )
    with cfg_cols[2]:
        st.markdown(
            '<div class="sf-sub" style="margin-top:26px">'
            "Tip: Close other apps using the phone camera before clicking <b>Start Monitoring</b>. "
            "If running on Streamlit Community Cloud instead of Windows locally, use "
            "<b>AI Detection &rarr; Laptop Camera (Browser)</b>.</div>",
            unsafe_allow_html=True,
        )

    controls = st.columns([1.15, 1.15, 1.35, 1.1, 1.25], gap="small")
    with controls[0]:
        start_clicked = st.button(
            "Start Monitoring",
            type="primary",
            key="live_cloud_start",
            disabled=not colab_ready,
            width="stretch",
        )
    with controls[1]:
        stop_clicked = st.button(
            "Stop Monitoring",
            key="live_cloud_stop",
            disabled=not monitoring,
            width="stretch",
        )
    with controls[2]:
        capture_clicked = st.button(
            "Capture & Analyze Now",
            key="live_cloud_capture",
            disabled=not colab_ready,
            width="stretch",
        )
    with controls[3]:
        resume_clicked = st.button(
            "Resume Cloud AI",
            key="live_cloud_resume",
            disabled=not (monitoring and paused),
            width="stretch",
        )
    with controls[4]:
        clear_clicked = st.button(
            "Clear Result",
            key="live_cloud_clear",
            width="stretch",
        )

    if start_clicked:
        try:
            db.set_setting("camera_index", int(selected_index))
        except DatabaseError as exc:
            flash_message("live_message", f"Could not save camera index: {exc}", "error")
            rerun_app()
        if mgr.is_monitoring():
            mgr.stop_monitoring()
        st.session_state["live_cloud_error_count"] = 0
        st.session_state["live_cloud_camera_errors"] = 0
        st.session_state["live_cloud_paused"] = False
        st.session_state["live_cloud_last_error"] = None
        st.session_state["live_cloud_last_sent_at"] = 0.0
        ok, message = mgr.start_monitoring()
        if ok:
            flash_message(
                "live_message",
                f"Cloud AI live monitoring started on camera index {int(selected_index)}.",
                "success",
            )
        else:
            flash_message("live_message", message, "error")
        rerun_app()

    if stop_clicked:
        mgr.stop_monitoring()
        st.session_state["live_cloud_paused"] = False
        st.session_state["live_cloud_camera_errors"] = 0
        st.session_state["live_cloud_last_sent_at"] = 0.0
        flash_message("live_message", "Monitoring stopped. Camera released.", "info")
        rerun_app()

    if resume_clicked:
        st.session_state["live_cloud_paused"] = False
        st.session_state["live_cloud_error_count"] = 0
        st.session_state["live_cloud_last_error"] = None
        st.session_state["live_cloud_last_sent_at"] = 0.0
        flash_message("live_message", "Cloud AI polling resumed.", "info")
        rerun_app()

    if clear_clicked:
        st.session_state.pop("live_result", None)
        st.session_state.pop("live_cloud_last_error", None)
        rerun_app()

    if capture_clicked:
        was_monitoring = mgr.is_monitoring()
        try:
            db.set_setting("camera_index", int(selected_index))
        except DatabaseError:
            pass
        if not was_monitoring:
            ok, message = mgr.connect_camera()
            if not ok:
                flash_message("live_message", message, "error")
                rerun_app()
        frame = mgr.get_frame()
        if not was_monitoring:
            mgr.disconnect_camera()
        if frame is None:
            err = mgr.camera.status().get("error") if mgr.camera else None
            flash_message("live_message", err or "Could not capture a frame from the camera.", "error")
            rerun_app()
        st.session_state["live_cloud_last_sent_at"] = time.monotonic()
        with st.spinner("Sending frame to Google Colab Cloud AI..."):
            result = _run_colab_frame_detection(
                frame,
                source=LIVE_CLOUD_SOURCE,
                connect_timeout=LIVE_CLOUD_CONNECT_TIMEOUT_S,
                read_timeout=LIVE_CLOUD_READ_TIMEOUT_S,
                force_save=True,
            )
        if result.get("success"):
            st.session_state["live_cloud_error_count"] = 0
            st.session_state["live_cloud_last_error"] = None
            st.session_state["live_cloud_last_check"] = datetime.now().strftime("%H:%M:%S")
            push_result(result, "live_result")
            flash_message("live_message", "Frame analyzed with Google Colab Cloud AI.", "success")
        else:
            st.session_state["live_cloud_last_error"] = result.get("error")
            flash_message("live_message", result.get("error") or "Cloud detection failed.", "error")
        rerun_app()

    camera_status = mgr.camera.status() if mgr.camera is not None else None
    cooldown_s = db.get_int("cooldown_seconds", 10)
    cooldown_left = mgr.event_manager.decision_engine.cooldown_remaining()
    st.markdown(
        '<div class="sf-badge-row" style="margin: 4px 0 10px 0">'
        + (badge("Camera connected", "green") if mgr.camera_connected()
           else badge("Camera disconnected", "gray"))
        + (badge("API configured", "green") if colab_ready else badge("Secrets missing", "amber"))
        + badge(f"Interval: {float(st.session_state['live_cloud_interval']):.1f}s", "cyan")
        + badge(f"Cooldown: {cooldown_s}s ({cooldown_left:.0f}s left)", "amber")
        + (badge(f"Camera error: {camera_status.get('error')}", "red")
           if camera_status and camera_status.get("error") else "")
        + '</div>',
        unsafe_allow_html=True,
    )

    section_title("Camera Feed")
    if hasattr(st, "fragment"):
        live_cloud_camera_view()
    else:  # pragma: no cover - very old Streamlit
        st.info("Upgrade Streamlit to enable automatic live frame updates.")

    if not monitoring:
        result = st.session_state.get("live_result")
        if result:
            section_title("Last Detection Result")
            if result.get("via_colab"):
                _render_colab_summary(result)
            render_result_block(result)


def page_live_monitoring() -> None:
    db = get_db()
    if _effective_cloud_mode():
        _page_live_monitoring_cloud(db)
        return
    if _is_cloud_deployment():
        _page_live_monitoring_browser_camera(db, use_colab=False)
        return
    mgr = get_manager()
    monitoring = mgr.is_monitoring()
    page_header(
        "Live Monitoring",
        "View the webcam feed, simulate PIR triggers and capture frames automatically.",
        mode_badge_html()
        + (badge("Monitoring active", "green") if monitoring else badge("Monitoring stopped", "gray")),
    )
    if db.get_bool("simulation_mode", True):
        st.markdown(
            '<div class="sf-mode-banner"><b>SIMULATION MODE</b> &nbsp;|&nbsp; Motion comes from '
            "the simulated PIR sensor, not a physical sensor. Images come from the laptop webcam. "
            "No ESP32 hardware is connected.</div>",
            unsafe_allow_html=True,
        )
    show_flash_message("live_message")

    controls = st.columns(5, gap="small")
    with controls[0]:
        start_clicked = st.button(
            "Start Monitoring", type="primary", key="live_start", width="stretch"
        )
    with controls[1]:
        stop_clicked = st.button("Stop Monitoring", key="live_stop", width="stretch")
    with controls[2]:
        simulate_clicked = st.button(
            "Simulate PIR Motion", key="live_simulate", width="stretch"
        )
    with controls[3]:
        capture_clicked = st.button("Capture Now", key="live_capture", width="stretch")
    with controls[4]:
        no_motion_clicked = st.button(
            "Simulate No Motion", key="live_nomotion", width="stretch"
        )

    if start_clicked:
        ok, message = mgr.start_monitoring()
        flash_message("live_message", message, "success" if ok else "error")
        rerun_app()
    if stop_clicked:
        mgr.stop_monitoring()
        flash_message("live_message", "Monitoring stopped. Camera released.", "info")
        rerun_app()
    if simulate_clicked:
        result = mgr.simulate_motion()
        if result.get("success"):
            push_result(result, "live_result")
        else:
            flash_message("live_message", result.get("error") or "Motion simulation failed.", "error")
        rerun_app()
    if capture_clicked:
        result = mgr.capture_now("Manual Capture")
        if result.get("success"):
            push_result(result, "live_result")
        else:
            flash_message("live_message", result.get("error") or "Capture failed.", "error")
        rerun_app()
    if no_motion_clicked:
        mgr.simulate_no_motion()
        flash_message("live_message", "Simulated PIR motion cleared (no motion).", "info")
        rerun_app()

    st.checkbox(
        "Auto-detect webcam motion with OpenCV background subtraction "
        "(optional; uses the configured cooldown to prevent duplicate events)",
        key="webcam_motion_enabled",
        value=st.session_state.get("webcam_motion_enabled", False),
    )

    camera_status = mgr.camera.status() if mgr.camera is not None else None
    st.markdown(
        '<div class="sf-badge-row" style="margin: 4px 0 10px 0">'
        + (badge("Camera connected", "green") if mgr.camera_connected()
           else badge("Camera disconnected", "gray"))
        + (badge(f"Camera error: {camera_status.get('error')}", "red")
           if camera_status and camera_status.get("error") else "")
        + badge(
            f"Cooldown: {db.get_int('cooldown_seconds', 10)}s "
            f"({mgr.event_manager.decision_engine.cooldown_remaining():.0f}s left)",
            "amber",
        )
        + badge(f"Threshold: {db.get_float('confidence_threshold', 0.45) * 100:.0f}%", "cyan")
        + '</div>',
        unsafe_allow_html=True,
    )

    section_title("Camera Feed")
    if hasattr(st, "fragment"):
        live_camera_view()
    else:  # pragma: no cover - very old Streamlit
        if st.button("Refresh Frame", key="live_refresh"):
            st.rerun()
        if mgr.is_monitoring():
            frame = mgr.get_frame()
            if frame is not None:
                show_image(bgr_to_rgb(frame), caption="Live webcam feed (laptop camera)")

    result = st.session_state.get("live_result")
    if result:
        section_title("Last Detection Result")
        render_result_block(result)


# ---------------------------------------------------------------------------
# Page: AI Detection
# ---------------------------------------------------------------------------
def page_ai_detection() -> None:
    db = get_db()
    use_api = _backend_enabled(db)
    use_colab = _effective_cloud_mode()
    mgr = None if use_colab else get_manager()
    detector = mgr.event_manager.detector if mgr is not None else None

    if use_colab:
        colab_ready = is_colab_configured()
        header_badges = badge("Google Colab Cloud AI", "cyan") + (
            badge("API configured", "green") if colab_ready else badge("Secrets missing", "amber")
        )
    elif use_api:
        header_badges = badge("Backend API", "cyan")
    else:
        header_badges = (
            badge(f"Model: {detector.model_name}", "cyan")
            + (badge("Model loaded", "green") if detector.is_loaded else badge("Model not loaded", "pink"))
        )
    page_header(
        "AI Object Detection",
        "Upload an image or capture a laptop camera photo to test YOLO detection and human / animal classification.",
        header_badges,
    )

    inference_mode = st.radio(
        "AI Inference Mode",
        ["default", "colab"],
        horizontal=True,
        format_func=lambda key: (
            "Google Colab Cloud AI"
            if key == "colab"
            else ("Backend API (Configured)" if use_api else "Local AI (YOLO)")
        ),
        key="ai_inference_mode",
    )
    use_colab = inference_mode == "colab"
    if not use_colab and mgr is None:
        mgr = get_manager()
        detector = mgr.event_manager.detector

    if use_colab and not is_colab_configured():
        st.warning(
            "Google Colab Cloud AI is not configured yet. Add COLAB_API_URL and COLAB_API_KEY "
            "to .streamlit/secrets.toml or environment variables before running cloud detection."
        )
    elif not use_colab and not use_api and detector is not None and not detector.is_loaded:
        st.error(
            "The AI model is not loaded. "
            + (detector.error or "Model file is missing.")
            + " Run 'python setup_model.py' once with internet access, or use the Settings page."
        )

    input_source = st.radio(
        "Input Source",
        ["Upload Image", "Laptop Camera (Browser)"],
        horizontal=True,
        key="ai_input_source",
    )

    if input_source == "Upload Image":
        section_title("Upload Test Image")
        uploaded = st.file_uploader(
            "Choose an image file (JPG, PNG, BMP or WebP)",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            key="ai_upload",
        )
        if use_colab:
            st.markdown(
                '<div class="sf-sub">Google Colab Cloud AI mode is active. Images are sent via '
                "HTTP POST to the configured Colab <span class=\"sf-mono\">/detect</span> endpoint "
                "using your secret API key. No local PyTorch inference is used.</div>",
                unsafe_allow_html=True,
            )
        elif use_api:
            api_url = str(db.get_setting("backend_api_url", "http://localhost:8000"))
            st.markdown(
                f'<div class="sf-sub">Backend API mode is active. Images are sent to '
                f'<span class="sf-mono">{esc(api_url)}/api/detect</span> for inference and storage.</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="sf-sub">The image is processed locally with the YOLO model. '
                "Each analysis is stored as a Manual Upload event (duplicate events inside the "
                "cooldown period are suppressed).</div>",
                unsafe_allow_html=True,
            )
        button_cols = st.columns([1, 1, 3])
        with button_cols[0]:
            analyze_clicked = st.button(
                "Analyze Image", type="primary", key="ai_analyze",
                disabled=uploaded is None, width="stretch",
            )
        with button_cols[1]:
            clear_clicked = st.button("Clear Result", key="ai_clear", width="stretch")

        if clear_clicked:
            st.session_state.pop("ai_result", None)
            st.session_state.pop("ai_message", None)
            rerun_app()
        if analyze_clicked and uploaded is not None:
            if use_colab:
                with st.spinner("Sending image to Google Colab Cloud AI..."):
                    result = _run_colab_detection(
                        uploaded.getvalue(),
                        filename=uploaded.name or "upload.jpg",
                        source="Manual Upload (Colab Cloud AI)",
                    )
            elif use_api:
                client = _get_backend_client(db)
                with st.spinner("Sending image to Backend API..."):
                    result = client.detect_image_bytes(
                        uploaded.getvalue(),
                        filename=uploaded.name or "upload.jpg",
                        source="Manual Upload (API)",
                        force_save=True,
                        include_image=True,
                    )
            else:
                with st.spinner("Running local AI detection..."):
                    result = mgr.event_manager.process_image_bytes(
                        uploaded.getvalue(), source="Manual Upload", force_save=True, trigger_alert=True
                    )
            if result.get("success"):
                push_result(result, "ai_result")
                flash_message("ai_message", "Analysis complete.", "success")
            else:
                st.session_state.pop("ai_result", None)
                flash_message("ai_message", result.get("error") or "Analysis failed.", "error")
            rerun_app()
    else:
        section_title("Capture Photo (Laptop Browser Camera)")
        if use_colab:
            st.markdown(
                '<div class="sf-sub">Google Colab Cloud AI mode is active. Newly captured photos '
                'are sent automatically to your Colab <span class="sf-mono">/detect</span> endpoint '
                "using your secret API key (once per capture, without re-sending on reruns). "
                "No local PyTorch inference is used.</div>",
                unsafe_allow_html=True,
            )
        elif use_api:
            api_url = str(db.get_setting("backend_api_url", "http://localhost:8000"))
            st.markdown(
                f'<div class="sf-sub">Backend API mode is active. Captured photos are sent to '
                f'<span class="sf-mono">{esc(api_url)}/api/detect</span> for inference and storage.</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="sf-sub">Capture a photo with your laptop camera, then click '
                "<b>Analyze Camera Photo</b> to run YOLO detection locally. Each analysis is stored "
                "as a Laptop Browser Camera event (duplicate events inside the cooldown period are "
                "suppressed). If camera access is denied, allow camera permission in your browser "
                "settings and reload the page.</div>",
                unsafe_allow_html=True,
            )

        camera_photo = None
        try:
            camera_photo = st.camera_input(
                "Take a photo with your laptop browser camera",
                key="ai_camera_input",
            )
        except Exception as exc:
            st.error(
                f"Browser camera is unavailable: {exc}. "
                "Check browser camera permissions or switch to Upload Image."
            )

        photo_bytes: bytes = b""
        photo_hash = ""
        camera_ready = False
        if camera_photo is not None:
            try:
                photo_bytes = camera_photo.getvalue()
                if not photo_bytes:
                    st.warning("The captured photo is empty. Please take another photo.")
                else:
                    preview_frame = load_image_from_bytes(photo_bytes)
                    show_image(
                        bgr_to_rgb(preview_frame),
                        caption="Captured camera photo (ready to analyze)",
                    )
                    photo_hash = hashlib.sha256(photo_bytes).hexdigest()
                    camera_ready = True
            except ImageProcessingError as exc:
                st.warning(f"Could not read the captured camera photo: {exc}")
            except Exception as exc:
                st.warning(f"Could not load the captured camera photo: {exc}")
        else:
            st.session_state.pop("colab_last_photo_hash", None)
            hint = (
                "No camera photo captured yet. Allow browser camera access if prompted "
                "and click Take Photo to send it automatically to Google Colab Cloud AI."
                if use_colab
                else "No camera photo captured yet. Allow browser camera access if prompted, "
                "click Take Photo, then click Analyze Camera Photo."
            )
            st.info(hint)

        button_cols = st.columns([1.3, 1, 2.7])
        with button_cols[0]:
            cam_btn_label = "Re-analyze with Colab" if use_colab else "Analyze Camera Photo"
            cam_analyze_clicked = st.button(
                cam_btn_label, type="primary", key="ai_camera_analyze",
                disabled=not camera_ready, width="stretch",
            )
        with button_cols[1]:
            cam_clear_clicked = st.button("Clear Result", key="ai_camera_clear", width="stretch")

        if cam_clear_clicked:
            st.session_state.pop("ai_result", None)
            st.session_state.pop("ai_message", None)
            rerun_app()

        auto_send_colab = (
            use_colab
            and camera_ready
            and st.session_state.get("colab_last_photo_hash") != photo_hash
        )
        if cam_analyze_clicked or auto_send_colab:
            if not photo_bytes:
                flash_message(
                    "ai_message",
                    "No camera photo to analyze. Please capture a photo first.",
                    "warning",
                )
                rerun_app()
            if use_colab:
                st.session_state["colab_last_photo_hash"] = photo_hash
            try:
                if use_colab:
                    with st.spinner("Sending photo to Google Colab Cloud AI..."):
                        result = _run_colab_detection(
                            photo_bytes,
                            filename=getattr(camera_photo, "name", None) or "browser_camera.jpg",
                            source="Laptop Browser Camera (Colab Cloud AI)",
                        )
                elif use_api:
                    client = _get_backend_client(db)
                    with st.spinner("Sending camera photo to Backend API..."):
                        result = client.detect_image_bytes(
                            photo_bytes,
                            filename=getattr(camera_photo, "name", None) or "browser_camera.jpg",
                            source="Laptop Browser Camera (API)",
                            force_save=True,
                            include_image=True,
                        )
                else:
                    with st.spinner("Running local AI detection on camera photo..."):
                        result = mgr.event_manager.process_image_bytes(
                            photo_bytes,
                            source="Laptop Browser Camera",
                            force_save=True,
                            trigger_alert=True,
                        )
            except Exception as exc:
                result = {"success": False, "error": f"Detection failed: {exc}"}

            if result.get("success"):
                push_result(result, "ai_result")
                msg = (
                    "Google Colab Cloud AI analysis complete."
                    if use_colab
                    else "Camera photo analysis complete."
                )
                flash_message("ai_message", msg, "success")
            else:
                st.session_state.pop("ai_result", None)
                flash_message(
                    "ai_message",
                    result.get("error") or "Camera photo analysis failed.",
                    "error",
                )
            rerun_app()

    show_flash_message("ai_message")

    result = st.session_state.get("ai_result")
    if result:
        section_title("Detection Result")
        if result.get("via_colab"):
            _render_colab_summary(result)
        render_result_block(result)
    elif input_source == "Laptop Camera (Browser)":
        empty_text = (
            "Capture a photo to send it automatically to <b>Google Colab Cloud AI</b> "
            "and see detected animals, confidence scores and detection count."
            if use_colab
            else "Capture a photo and click <b>Analyze Camera Photo</b> to see "
            "bounding boxes, confidence scores and the classification result."
        )
        st.markdown(f'<div class="sf-empty">{empty_text}</div>', unsafe_allow_html=True)
    else:
        st.markdown(
            '<div class="sf-empty">Upload an image and click <b>Analyze Image</b> to see '
            "bounding boxes, confidence scores and the classification result.</div>",
            unsafe_allow_html=True,
        )

    with st.expander("Supported classes and classification notes"):
        st.markdown(
            "- **Humans:** person\n"
            "- **Animals:** dog, cat, cow, sheep, horse, bird, bear, elephant\n"
            "- **Other objects:** bicycle, car, motorcycle, bus, truck, and other COCO classes\n\n"
            "The pretrained YOLOv8n model uses 80 COCO classes. It **cannot identify every "
            "animal species** (for example wild boar or monkey). Custom labels can be added "
            "later with a custom-trained model and `register_animal_class()` in "
            "`detection/classification.py`.\n\n"
            f"Current confidence threshold: **{db.get_float('confidence_threshold', 0.45):.2f}** "
            "(change it on the Settings page)."
        )


# ---------------------------------------------------------------------------
# Page: Detection History
# ---------------------------------------------------------------------------
def page_detection_history() -> None:
    db = get_db()
    page_header(
        "Detection History",
        "Browse, filter and inspect all saved detection events from the local database.",
        mode_badge_html(),
    )
    show_flash_message("history_message")

    category_labels = {
        "All detections": "all",
        "Humans": "human",
        "Animals": "animal",
        "Other objects": "other",
        "Intrusion events only": "intrusion",
    }
    filters = st.columns([1.2, 1.1, 1.1, 1.1], gap="medium")
    with filters[0]:
        category_choice = st.selectbox(
            "Category", list(category_labels.keys()), key="hist_category"
        )
    with filters[1]:
        use_dates = st.checkbox("Filter by date range", key="hist_use_dates")
    with filters[2]:
        date_from = st.date_input(
            "From", value=date.today(), key="hist_date_from", disabled=not use_dates
        )
    with filters[3]:
        date_to = st.date_input(
            "To", value=date.today(), key="hist_date_to", disabled=not use_dates
        )

    date_from_str = date_from.isoformat() if use_dates and date_from else None
    date_to_str = date_to.isoformat() if use_dates and date_to else None
    if date_from_str and date_to_str and date_from_str > date_to_str:
        st.warning("The start date is after the end date. Swap the dates to see results.")
        return

    try:
        events = db.get_events(
            category=category_labels[category_choice],
            date_from=date_from_str,
            date_to=date_to_str,
        )
    except DatabaseError as exc:
        st.error(f"Database error: {exc}")
        return

    head_cols = st.columns([4, 1])
    with head_cols[0]:
        st.markdown(
            f'<div class="sf-sub" style="margin-top:6px">Showing '
            f'<b style="color:#2f8a4e">{len(events)}</b> event(s) from the local SQLite database.</div>',
            unsafe_allow_html=True,
        )
    with head_cols[1]:
        if st.button("Refresh", key="hist_refresh", width="stretch"):
            rerun_app()

    if not events:
        st.markdown(
            '<div class="sf-empty" style="margin-top:12px">No detection events match these '
            "filters. Simulate motion on the Hardware Simulation page or analyze an image on "
            "the AI Detection page.</div>",
            unsafe_allow_html=True,
        )
        return

    for ev in events:
        _render_history_card(ev, db)


def _render_history_card(ev: EventRecord, db: Database) -> None:
    with st.container(border=True):
        cols = st.columns([1.0, 2.2, 0.55], gap="medium")
        with cols[0]:
            path = resolve_path(ev.image_path) if ev.image_path else None
            image_ok = False
            if path is not None and path.exists():
                try:
                    show_image(bgr_to_rgb(load_image(path)))
                    image_ok = True
                except ImageProcessingError as exc:
                    st.warning(f"Invalid image: {exc}")
            if not image_ok:
                reason = "No image saved for this event." if not ev.image_path else (
                    f"Image file is missing: {ev.image_path}"
                )
                st.markdown(
                    f'<div class="sf-empty" style="padding:16px 10px">{esc(reason)}</div>',
                    unsafe_allow_html=True,
                )
        with cols[1]:
            st.markdown(
                '<div class="sf-badge-row" style="margin-bottom:8px">'
                f'{event_type_badge(ev.event_type, ev.detection_status)}'
                f'<span class="sf-mono sf-sub" style="margin:0">Event #{ev.event_id}</span>'
                '</div>'
                + _kv_html("Object", ev.object_class or "-")
                + _kv_html("Confidence", f"{ev.confidence * 100:.0f}%")
                + _kv_html("Number of objects", ev.object_count)
                + _kv_html("Date and time", ev.timestamp)
                + _kv_html("Source", ev.source or "-")
                + _kv_html("Image path", ev.image_path or "-"),
                unsafe_allow_html=True,
            )
            if image_ok:
                with st.expander(f"Inspect captured image (Event #{ev.event_id})"):
                    show_image(bgr_to_rgb(load_image(path)), caption=ev.image_path)
        with cols[2]:
            if st.button("Delete", key=f"delete_event_{ev.event_id}", width="stretch"):
                try:
                    db.delete_event(ev.event_id)
                    flash_message(
                        "history_message",
                        f"Event #{ev.event_id} deleted from the database.",
                        "success",
                    )
                except DatabaseError as exc:
                    flash_message("history_message", f"Delete failed: {exc}", "error")
                rerun_app()


# ---------------------------------------------------------------------------
# Page: Hardware Simulation
# ---------------------------------------------------------------------------
def page_hardware_simulation() -> None:
    db = get_db()
    cloud_mode = _effective_cloud_mode()
    mgr = get_cloud_manager() if cloud_mode else get_manager()
    status = mgr.status()
    pir_status = status["pir"]
    camera_status = status["camera"]
    model_status = status["model"]
    sim_mode = db.get_bool("simulation_mode", True)

    page_header(
        "Hardware Simulation",
        "Test motion triggers, webcam capture and image upload without physical hardware.",
        (badge("Simulation mode", "amber") if sim_mode else badge("Hardware mode", "cyan"))
        + (badge("Google Colab Cloud AI", "cyan") if cloud_mode else "")
        + (badge("Monitoring active", "green") if status["monitoring"] else badge("Monitoring stopped", "gray")),
    )

    st.markdown(
        '<div class="sf-mode-banner"><b>SIMULATION MODE</b> &nbsp;|&nbsp; '
        "No physical PIR sensor, ESP32-CAM or MicroSD card is connected. "
        "The PIR sensor is simulated in software. Images come from the laptop webcam or a manual upload.</div>",
        unsafe_allow_html=True,
    )
    if not sim_mode:
        st.warning(
            "Simulation Mode is disabled in Settings. ESP32 hardware support is a placeholder "
            "only in this version, so the simulated PIR and laptop webcam are still used for testing."
        )
    show_flash_message("sim_message")

    if cloud_mode:
        ai_card = card(
            "AI Inference",
            "CLOUD AI",
            ("Google Colab Cloud AI (configured)"
             if is_colab_configured()
             else "Google Colab Cloud AI (secrets missing)"),
            "cyan",
            value_class="cyan",
        )
    else:
        ai_card = card(
            "AI Model",
            "LOADED" if model_status["loaded"] else "NOT LOADED",
            str(model_status["model_name"]),
            "green" if model_status["loaded"] else "pink",
            value_class="green" if model_status["loaded"] else "pink",
        )

    render_cards([
        card(
            "Simulated PIR Sensor",
            "MONITORING" if pir_status["monitoring"] else "STOPPED",
            f"Simulated by software - motion events: {pir_status['motion_events']}",
            "green" if pir_status["monitoring"] else "amber",
            value_class="green" if pir_status["monitoring"] else "amber",
        ),
        card(
            "Simulated Camera",
            "CONNECTED" if camera_status["connected"] else "DISCONNECTED",
            f"Laptop webcam - device index {camera_status['device_index']}",
            "green" if camera_status["connected"] else "amber",
            value_class="green" if camera_status["connected"] else "amber",
        ),
        card(
            "Monitoring",
            "RUNNING" if status["monitoring"] else "IDLE",
            ("Simulated PIR is armed" if status["monitoring"] else "Start monitoring to arm the PIR"),
            "green" if status["monitoring"] else "cyan",
            value_class="green" if status["monitoring"] else "cyan",
        ),
        ai_card,
    ])

    # ---------------------------------------------------------- PIR controls
    section_title("PIR Sensor Simulator")
    st.markdown(
        '<div class="sf-sub" style="margin-bottom:8px">Start monitoring, then click '
        "<b>Simulate Motion</b> (same as a PIR trigger). The webcam captures an image and the "
        "AI detection pipeline runs on it. Repeated triggers inside the cooldown period are "
        "recorded once.</div>",
        unsafe_allow_html=True,
    )
    row = st.columns(5, gap="small")
    with row[0]:
        start_clicked = st.button(
            "Start Monitoring", type="primary", key="sim_start", width="stretch"
        )
    with row[1]:
        stop_clicked = st.button("Stop Monitoring", key="sim_stop", width="stretch")
    with row[2]:
        motion_clicked = st.button("Simulate Motion", key="sim_motion", width="stretch")
    with row[3]:
        no_motion_clicked = st.button("Simulate No Motion", key="sim_nomotion", width="stretch")
    with row[4]:
        capture_clicked = st.button("Capture Image", key="sim_capture", width="stretch")

    if start_clicked:
        if _is_cloud_deployment():
            flash_message(
                "sim_message",
                "Server-side OpenCV webcams are unavailable on Streamlit Cloud. "
                "Use Live Monitoring or AI Detection (Browser Camera), or Manual Image Upload below.",
                "info",
            )
            rerun_app()
        ok, message = mgr.start_monitoring()
        flash_message("sim_message", message, "success" if ok else "error")
        rerun_app()
    if stop_clicked:
        mgr.stop_monitoring()
        flash_message("sim_message", "Monitoring stopped. Camera released.", "info")
        rerun_app()
    if motion_clicked:
        if cloud_mode or _is_cloud_deployment():
            flash_message(
                "sim_message",
                "Server-side camera capture is disabled in this mode/environment. "
                "Use Manual Image Upload below or Live Monitoring / AI Detection (Browser Camera).",
                "info",
            )
            rerun_app()
        result = mgr.simulate_motion()
        if result.get("success"):
            push_result(result, "sim_result")
        else:
            flash_message("sim_message", result.get("error") or "Motion simulation failed.", "error")
        rerun_app()
    if no_motion_clicked:
        mgr.simulate_no_motion()
        flash_message("sim_message", "Simulated PIR set to no motion.", "info")
        rerun_app()
    if capture_clicked:
        if cloud_mode or _is_cloud_deployment():
            flash_message(
                "sim_message",
                "Server-side camera capture is disabled in this mode/environment. "
                "Use Manual Image Upload below or Live Monitoring / AI Detection (Browser Camera).",
                "info",
            )
            rerun_app()
        result = mgr.capture_now("Manual Capture (Simulation)")
        if result.get("success"):
            push_result(result, "sim_result")
        else:
            flash_message("sim_message", result.get("error") or "Capture failed.", "error")
        rerun_app()

    # ------------------------------------------------------ camera controls
    section_title("Simulated Camera")
    cam_cols = st.columns([2.4, 1, 1], gap="medium")
    with cam_cols[0]:
        cam_error = camera_status.get("error")
        info = (
            f"<b>{esc(camera_status['name'])}</b><br>"
            f"Device index: {camera_status['device_index']} &nbsp;&middot;&nbsp; "
            f"Status: {'connected' if camera_status['connected'] else 'disconnected'}"
        )
        if cam_error:
            info += f' &nbsp;&middot;&nbsp; <span style="color:#b33a3a">Last error: {esc(str(cam_error))}</span>'
        st.markdown(
            f'<div class="sf-card"><div class="sf-label">Laptop webcam</div>'
            f'<div class="sf-sub" style="margin-top:6px; color:#3c5a49">{info}</div></div>',
            unsafe_allow_html=True,
        )
    with cam_cols[1]:
        if st.button("Connect Camera", key="sim_cam_connect", width="stretch"):
            if _is_cloud_deployment():
                flash_message(
                    "sim_message",
                    "Server-side OpenCV webcams are unavailable on Streamlit Cloud. "
                    "Use Browser Camera on Live Monitoring / AI Detection instead.",
                    "info",
                )
            else:
                ok, message = mgr.connect_camera()
                flash_message("sim_message", message, "success" if ok else "error")
            rerun_app()
    with cam_cols[2]:
        if st.button("Disconnect Camera", key="sim_cam_disconnect", width="stretch"):
            mgr.disconnect_camera()
            flash_message("sim_message", "Camera disconnected and released.", "info")
            rerun_app()

    # ------------------------------------------------------ result + upload
    result = st.session_state.get("sim_result")
    if result:
        section_title("Simulation Result")
        render_result_block(result)

    section_title("Manual Image Upload (Camera Test)")
    sim_upload = st.file_uploader(
        "Upload an image to simulate a camera capture",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        key="sim_upload",
    )
    if st.button(
        "Process Uploaded Image", key="sim_process_upload",
        disabled=sim_upload is None, type="primary",
    ):
        if cloud_mode:
            with st.spinner("Sending image to Google Colab Cloud AI..."):
                result = _run_colab_detection(
                    sim_upload.getvalue(),
                    filename=sim_upload.name or "simulation_upload.jpg",
                    source="Manual Upload (Colab Cloud AI - Simulation)",
                )
        else:
            with st.spinner("Running local AI detection..."):
                result = mgr.event_manager.process_image_bytes(
                    sim_upload.getvalue(),
                    source="Manual Upload (Simulation)",
                    force_save=True,
                    trigger_alert=True,
                )
        if result.get("success"):
            push_result(result, "sim_result")
            flash_message("sim_message", "Uploaded image processed.", "success")
        else:
            flash_message("sim_message", result.get("error") or "Processing failed.", "error")
        rerun_app()

    # ---------------------------------------- backend-connected ESP32 devices
    if _backend_enabled(db):
        section_title("Connected ESP32-CAM Devices (via Backend API)")
        client = _get_backend_client(db)
        ok, payload = client.list_devices()
        if not ok:
            st.warning(f"Could not fetch devices from backend: {payload}")
        else:
            devices = payload.get("devices") or []
            if not devices:
                st.markdown(
                    '<div class="sf-empty">No ESP32-CAM devices have checked in yet. '
                    'POST heartbeats or JPEGs to <span class="sf-mono">/api/device/upload</span>.</div>',
                    unsafe_allow_html=True,
                )
            else:
                for dev in devices:
                    state_badge = badge("ONLINE", "green") if dev.get("online") else badge("OFFLINE", "gray")
                    st.markdown(
                        '<div class="sf-card accent-cyan">'
                        f'<div style="display:flex;justify-content:space-between;align-items:center">'
                        f'<b>{esc(str(dev.get("name") or dev.get("device_id")))}</b>{state_badge}</div>'
                        + _kv_html("Device ID", dev.get("device_id", ""))
                        + _kv_html("IP address", dev.get("ip_address") or "-")
                        + _kv_html("Motion / Uploads", f"{dev.get('motion_count', 0)} / {dev.get('upload_count', 0)}")
                        + _kv_html("Last seen", dev.get("last_seen") or "-")
                        + '</div>',
                        unsafe_allow_html=True,
                    )

    # -------------------------------------------------- future hardware info
    section_title("Future Hardware Integration (Placeholder)")
    esp = status["esp32"]
    st.markdown(
        '<div class="sf-card accent-cyan">'
        f'<div class="sf-label">{esc(esp["name"])}</div>'
        '<div style="margin:8px 0">' + badge("Not connected - placeholder", "cyan") + '</div>'
        + _kv_html("Mode", esp["mode"])
        + _kv_html("Planned sensor", "HC-SR501 PIR on ESP32 GPIO")
        + _kv_html("Planned camera", "ESP32-CAM with OV2640 sensor")
        + _kv_html("Module", "hardware/esp32_controller.py")
        + '<div class="sf-sub" style="margin-top:8px">No ESP32 hardware, Wi-Fi or internet is '
        "needed to run the current application. The placeholder interface receives motion events "
        "and captured images over the local network in a future phase.</div></div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Page: Hardware Setup Guide
# ---------------------------------------------------------------------------
def page_hardware_setup() -> None:
    page_header(
        "Hardware Setup Guide",
        "Simple steps to build and test the ESP32-CAM and PIR sensor setup for SFIDS.",
        badge("Hardware guide", "green") + badge("Placeholder only", "amber"),
    )
    st.markdown(
        '<div class="sf-note warn"><b>Important:</b> The ESP32 hardware controller in this '
        "version is a placeholder only. SFIDS does not yet receive motion events or images from "
        "the ESP32-CAM. Simulation mode and the laptop webcam are the working features. "
        "Use this guide to prepare the hardware for a future update.</div>",
        unsafe_allow_html=True,
    )

    # ----------------------------------------------------------- 1. parts
    section_title("1. Parts You Need")
    st.markdown(
        "| Part | Quantity | Purpose |\n"
        "|---|---|---|\n"
        "| ESP32-CAM (AI Thinker) with OV2640 camera | 1 | Camera and controller board |\n"
        "| ESP32-CAM-MB USB programmer | 1 | Connects the board to a computer for firmware upload |\n"
        "| HC-SR501 PIR motion sensor | 1 | Detects motion near the monitored area |\n"
        "| MicroSD card, 4-32 GB, FAT32 (optional) | 1 | Local image storage on the board |\n"
        "| 5 V power supply, 2 A or more | 1 | Stable power for the ESP32-CAM |\n"
        "| Jumper wires, female to female | 6 or more | Connect the PIR, buzzer and power |\n"
        "| USB data cable | 1 | Connects the ESP32-CAM-MB to the computer |\n"
        "| Active buzzer with transistor or module (optional) | 1 | Local sound at the farm |\n"
        "| Waterproof enclosure (optional) | 1 | Protects the board outdoors |"
    )

    # --------------------------------------------------------- 2. wiring
    section_title("2. Wiring Diagram")
    st.markdown(
        '<div class="sf-wire-box">'
        '<svg viewBox="0 0 760 360" xmlns="http://www.w3.org/2000/svg" role="img" '
        'aria-label="Wiring diagram: HC-SR501 PIR to ESP32-CAM and optional buzzer">'
        '<rect x="20" y="55" width="200" height="210" rx="16" fill="#f0f8f2" stroke="#9fd3b0" stroke-width="2"/>'
        '<text x="120" y="86" text-anchor="middle" font-size="15" font-weight="700" fill="#22352b">HC-SR501 PIR</text>'
        '<text x="120" y="106" text-anchor="middle" font-size="12" fill="#5e7a68">Motion sensor</text>'
        '<text x="120" y="134" text-anchor="middle" font-size="11" fill="#5e7a68">4.5-20 V input, 3.3 V OUT</text>'
        '<text x="120" y="170" text-anchor="middle" font-size="11" fill="#5e7a68">2 knobs: time and</text>'
        '<text x="120" y="186" text-anchor="middle" font-size="11" fill="#5e7a68">sensitivity</text>'
        '<text x="120" y="228" text-anchor="middle" font-size="11" fill="#5e7a68">Warm-up: 30-60 s</text>'
        '<text x="208" y="130" text-anchor="end" font-size="12" font-weight="700" fill="#b33a3a">VCC</text>'
        '<text x="208" y="185" text-anchor="end" font-size="12" font-weight="700" fill="#33495a">GND</text>'
        '<text x="208" y="240" text-anchor="end" font-size="12" font-weight="700" fill="#2c7a45">OUT</text>'
        '<circle cx="220" cy="125" r="4" fill="#d9534f"/>'
        '<circle cx="220" cy="180" r="4" fill="#5e7a68"/>'
        '<circle cx="220" cy="235" r="4" fill="#3a9b5c"/>'
        '<rect x="480" y="45" width="250" height="280" rx="16" fill="#eef8fc" stroke="#a9d5e3" stroke-width="2"/>'
        '<text x="605" y="80" text-anchor="middle" font-size="15" font-weight="700" fill="#22352b">ESP32-CAM (AI Thinker)</text>'
        '<text x="605" y="100" text-anchor="middle" font-size="12" fill="#5e7a68">Camera and controller board</text>'
        '<text x="605" y="122" text-anchor="middle" font-size="11" fill="#5e7a68">Camera pins are fixed. Do not reassign them.</text>'
        '<text x="492" y="130" font-size="12" font-weight="700" fill="#b33a3a">5V</text>'
        '<text x="492" y="185" font-size="12" font-weight="700" fill="#33495a">GND</text>'
        '<text x="492" y="240" font-size="12" font-weight="700" fill="#2c7a45">GPIO13</text>'
        '<text x="492" y="300" font-size="12" font-weight="700" fill="#9c6b12">GPIO14</text>'
        '<circle cx="480" cy="125" r="4" fill="#d9534f"/>'
        '<circle cx="480" cy="180" r="4" fill="#5e7a68"/>'
        '<circle cx="480" cy="235" r="4" fill="#3a9b5c"/>'
        '<circle cx="480" cy="295" r="4" fill="#c98a1b"/>'
        '<path d="M220 125 H480" stroke="#d9534f" stroke-width="3" fill="none"/>'
        '<path d="M220 180 H480" stroke="#5e7a68" stroke-width="3" fill="none"/>'
        '<path d="M220 235 H480" stroke="#3a9b5c" stroke-width="3" fill="none"/>'
        '<rect x="285" y="108" width="130" height="18" rx="6" fill="#ffffff"/>'
        '<text x="350" y="121" text-anchor="middle" font-size="11" font-weight="700" fill="#b33a3a">5 V power</text>'
        '<rect x="285" y="163" width="130" height="18" rx="6" fill="#ffffff"/>'
        '<text x="350" y="176" text-anchor="middle" font-size="11" font-weight="700" fill="#33495a">GND (common)</text>'
        '<rect x="278" y="218" width="144" height="18" rx="6" fill="#ffffff"/>'
        '<text x="350" y="231" text-anchor="middle" font-size="11" font-weight="700" fill="#2c7a45">GPIO13 (PIR signal)</text>'
        '<rect x="20" y="300" width="230" height="42" rx="12" fill="#fff9e6" stroke="#f0d48f" stroke-width="2"/>'
        '<text x="135" y="326" text-anchor="middle" font-size="12" font-weight="700" fill="#7a5a13">Active buzzer (optional)</text>'
        '<path d="M480 295 H390 V321 H250" stroke="#c98a1b" stroke-width="3" stroke-dasharray="7 5" fill="none"/>'
        '<text x="386" y="286" text-anchor="middle" font-size="11" font-weight="700" fill="#9c6b12">Optional: GPIO14 via transistor or buzzer module</text>'
        '<rect x="480" y="300" width="250" height="42" rx="12" fill="#fff9e6" stroke="#f0d48f" stroke-width="2"/>'
        '<text x="605" y="317" text-anchor="middle" font-size="11" font-weight="700" fill="#7a5a13">Power: 5 V supply, 2 A or more</text>'
        '<text x="605" y="333" text-anchor="middle" font-size="11" fill="#7a5a13">Do not power the board from the 3.3 V pin</text>'
        '</svg></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="sf-sub" style="margin-bottom:10px">'
        '<span style="color:#b33a3a;font-weight:700">Red = 5 V power</span> &nbsp;|&nbsp; '
        '<span style="color:#33495a;font-weight:700">Black = GND</span> &nbsp;|&nbsp; '
        '<span style="color:#2c7a45;font-weight:700">Green = PIR signal</span> &nbsp;|&nbsp; '
        '<span style="color:#9c6b12;font-weight:700">Dashed amber = optional buzzer</span>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        "| From | To ESP32-CAM | Wire color (example) | Notes |\n"
        "|---|---|---|---|\n"
        "| HC-SR501 VCC | 5V | Red | Use 5 V from the supply. The PIR accepts 4.5-20 V. |\n"
        "| HC-SR501 GND | GND | Black | Common ground for all parts. |\n"
        "| HC-SR501 OUT | GPIO13 | Green | Motion signal. PIR OUT is 3.3 V logic and is safe for the ESP32. |\n"
        "| Buzzer module IN (optional) | GPIO14 | Amber | Use a buzzer module or an NPN transistor. Never drive a bare buzzer directly from a GPIO pin. |\n"
        "| Buzzer module VCC and GND (optional) | 5V and GND | Red and black | Use the same 5 V supply and a common ground. |"
    )

    # ------------------------------------------------------ 3. precautions
    section_title("3. Power and GPIO Precautions")
    st.markdown(
        '<div class="sf-card accent-amber">'
        '<div class="sf-guide-list" style="margin-top:0">'
        "<ul>"
        "<li>Power the ESP32-CAM from its <b>5V</b> and <b>GND</b> pins with a 5 V supply that can "
        "give at least <b>2 A</b>. The 3.3V pin is not a power input for the board.</li>"
        "<li>Do not use the external 5 V supply and the USB programmer at the same time. "
        "Unplug the programmer before you connect the external supply.</li>"
        "<li>Connect all grounds together: ESP32-CAM GND, HC-SR501 GND and buzzer supply GND.</li>"
        "<li>Wi-Fi and camera start-up draw short high-current peaks. A weak supply or long thin "
        "wires can cause brownout resets (the board restarts again and again).</li>"
        "<li>The HC-SR501 needs about <b>30-60 seconds</b> to warm up after power on. It can "
        "trigger without motion during warm-up.</li>"
        "<li>GPIO13 is used for the PIR signal. A MicroSD card in 4-bit mode also uses GPIO13. "
        "Use SD 1-bit mode in the firmware, or do not use the SD card together with the PIR.</li>"
        "<li>Do not use these pins for the PIR or buzzer: GPIO0 (boot and camera clock), "
        "GPIO16 (PSRAM), GPIO4 (flash LED), GPIO12 and GPIO15 (boot straps), GPIO1 and GPIO3 "
        "(USB serial). The camera uses internal pins; do not reassign them.</li>"
        "<li>The PIR has two small knobs. <b>Time</b> sets how long OUT stays high after motion. "
        "<b>Sensitivity</b> sets the detection range. Turn them with a small screwdriver.</li>"
        "<li>The optional buzzer is for local sound at the farm. The SFIDS alert sound on the "
        "laptop is separate and works without this buzzer.</li>"
        "</ul></div></div>",
        unsafe_allow_html=True,
    )

    # -------------------------------------------------------- 4. software
    section_title("4. Software Setup (Arduino IDE)")
    st.markdown(
        "1. Install **Arduino IDE 2.x** from `arduino.cc`."
    )
    st.markdown(
        "2. Add the ESP32 board package: **File > Preferences > Additional boards manager URLs** "
        "and add `https://espressif.github.io/arduino-esp32/package_esp32_index.json`. "
        "Then open **Tools > Board > Boards Manager**, search for `esp32` by Espressif "
        "Systems and install it."
    )
    st.markdown(
        "3. Select the board: **Tools > Board > ESP32 Arduino > AI Thinker ESP32-CAM**."
    )
    st.markdown(
        "4. Plug the ESP32-CAM into the **ESP32-CAM-MB** programmer. Connect the programmer "
        "to the computer with a USB **data** cable. Select the new COM port in **Tools > Port**."
    )
    st.markdown(
        "5. Set **Tools > Upload Speed** to `115200`. Use `921600` only if your cable is reliable."
    )
    st.markdown(
        "6. Put the board in upload mode: press and hold the **IO0** button on the programmer, "
        "press and release **RST**, then release **IO0**. If your board has no buttons, "
        "connect GPIO0 to GND with a jumper wire."
    )
    st.markdown(
        "7. Open the firmware sketch and click **Upload**. Wait for the message "
        "`Done uploading`."
    )
    st.markdown(
        "8. Press **RST** once to run the firmware. Remove the GPIO0 to GND jumper wire "
        "if you added one."
    )
    st.markdown(
        "9. Open the **Serial Monitor** at `115200` baud to see messages and the board IP address."
    )
    st.markdown(
        "10. Test the PIR first with the small sketch below. Then flash the camera firmware, "
        "for example the **CameraWebServer** example (board: AI Thinker ESP32-CAM, with your "
        "Wi-Fi name and password)."
    )
    st.markdown(
        '<div class="sf-label" style="margin-top:6px">PIR test sketch (GPIO13)</div>',
        unsafe_allow_html=True,
    )
    st.code(
        "const int PIR_PIN = 13;  // HC-SR501 OUT -> GPIO13\n\n"
        "void setup() {\n"
        "  Serial.begin(115200);\n"
        "  pinMode(PIR_PIN, INPUT);\n"
        "  Serial.println(\"PIR test started. Wait 60 s for warm-up.\");\n"
        "}\n\n"
        "void loop() {\n"
        "  if (digitalRead(PIR_PIN) == HIGH) {\n"
        "    Serial.println(\"Motion detected!\");\n"
        "    delay(1000);  // avoid many prints for one event\n"
        "  }\n"
        "}",
        language="cpp",
    )

    # --------------------------------------------------- 5. test hardware
    section_title("5. Test the PIR and Camera")
    st.markdown(
        '<div class="sf-card accent-green">'
        '<div class="sf-label">PIR sensor test</div>'
        '<ul class="sf-guide-list">'
        "<li>Power the board and wait 60 seconds for the PIR warm-up.</li>"
        "<li>Open Serial Monitor at 115200 baud.</li>"
        "<li>Move your hand in front of the PIR dome. The small LED on the PIR module "
        "lights up, and Serial Monitor shows <b>Motion detected!</b></li>"
        "<li>If there is no trigger, turn the sensitivity knob clockwise a little and test again.</li>"
        "</ul></div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="sf-card accent-cyan">'
        '<div class="sf-label">Camera test</div>'
        '<ul class="sf-guide-list">'
        "<li>Flash the camera firmware and open Serial Monitor at 115200 baud.</li>"
        "<li>Write down the IP address shown in Serial Monitor, for example "
        "`192.168.1.50`. The board and the laptop must use the same Wi-Fi network.</li>"
        "<li>Open `http://&lt;esp32-ip&gt;/` in a web browser. For the standard "
        "CameraWebServer example, the live stream is at `http://&lt;esp32-ip&gt;:81/stream`.</li>"
        "<li>If the image is dark, check the camera ribbon cable. If the image is missing, "
        "check that the board is set to <b>AI Thinker ESP32-CAM</b>.</li>"
        "</ul></div>",
        unsafe_allow_html=True,
    )

    # ----------------------------------------------- 6. connect to SFIDS
    section_title("6. Connect the ESP32 to the SFIDS App")
    st.markdown(
        '<div class="sf-note"><b>Not functional yet:</b> The current SFIDS version does not '
        "receive motion events or images from the ESP32-CAM. The file "
        "<span class=\"sf-mono\">hardware/esp32_controller.py</span> contains placeholder "
        "classes only. Real hardware mode does not work in this version.</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "**Working setup in this version (Keep Simulation Mode ON):**\n"
        "1. Open **Settings** and keep **Simulation Mode** selected. Click **Save Settings**.\n"
        "2. Open **Live Monitoring** or **Hardware Simulation** and click **Start Monitoring**.\n"
        "3. Click **Simulate PIR Motion**. The app captures a frame from the laptop webcam "
        "and runs the same AI detection, database and alert steps.\n"
        "4. For a test without a webcam, upload an image on **AI Detection** or "
        "**Hardware Simulation**."
    )
    st.markdown(
        "**Future connection plan (not implemented):** The firmware will send each JPEG capture "
        "to the laptop over local Wi-Fi after a PIR trigger. The app will pass that image through "
        "the same YOLO detection pipeline. No cloud service is needed."
    )
    st.markdown(
        "**How to change the mode setting in the app:**\n"
        "1. Open **Settings**.\n"
        "2. In **Detection and Capture**, clear the **Simulation Mode** checkbox.\n"
        "3. Click **Save Settings**.\n"
        "4. The sidebar badge changes to **HARDWARE**, and the banner shows "
        "**Hardware mode (placeholder)**.\n"
        "5. In this version, the simulated PIR and laptop webcam are still used when the mode "
        "is off. The app shows a warning that ESP32 hardware support is a placeholder only. "
        "Select **Simulation Mode** again to remove the warning."
    )

    # ------------------------------------------------------- 7. troubleshooting
    section_title("7. Troubleshooting")
    st.markdown(
        "| Problem | What to check |\n"
        "|---|---|\n"
        "| Board not found by the computer | Use a USB **data** cable, not a charge-only cable. "
        "Install the USB-to-serial driver for the programmer (for example CH340 or CP2102). "
        "Try another USB port. |\n"
        "| Upload fails or stops at `Connecting...` | Put the board in upload mode again: hold IO0, "
        "press RST, release IO0. Lower the upload speed to 115200. Check the selected COM port. |\n"
        "| PIR triggers all the time | Wait 60 seconds after power on. Turn the sensitivity knob "
        "counter-clockwise a little. Keep the sensor away from heat, sunlight and moving curtains. |\n"
        "| PIR never triggers | Check the VCC, GND and OUT wires. Turn the sensitivity knob clockwise. "
        "Check that OUT goes to GPIO13 and the sketch reads GPIO13. |\n"
        "| Board restarts again and again | Use a 5 V supply rated 2 A or more. Use short, thick wires. "
        "Unplug the USB programmer when the external supply is connected. |\n"
        "| Camera image is missing or dark | Check the camera ribbon cable and connector. "
        "Select the AI Thinker ESP32-CAM board. Do not reassign camera pins. |\n"
        "| No text in Serial Monitor | Set the baud rate to **115200**. Press RST after opening the "
        "Serial Monitor. Check the correct COM port. |\n"
        "| MicroSD card does not work with the PIR | The SD card in 4-bit mode uses GPIO13. Use SD "
        "1-bit mode in the firmware, or remove the SD card. |\n"
        "| No sound from the buzzer | Use an active buzzer module or a transistor driver. Check the "
        "module VCC and GND. Do not connect a bare buzzer directly to a GPIO pin. |"
    )
    st.markdown(
        '<div class="sf-sub" style="margin-top:8px">Wiring references: AI Thinker ESP32-CAM '
        "pinout (Random Nerd Tutorials), ESP32-CAM with PIR sensor guide (SolderHub), "
        "motion-activated ESP32-CAM guide (MakerGuides). Check your own board version before "
        "you connect power.</div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Page: Settings
# ---------------------------------------------------------------------------
def page_settings() -> None:
    db = get_db()
    cloud_mode = _effective_cloud_mode()
    mgr = None if cloud_mode else get_manager()
    event_mgr = get_cloud_event_manager() if cloud_mode else mgr.event_manager
    settings = db.get_all_settings()
    page_header(
        "Settings",
        "Configure detection, capture, storage and alert behaviour. Settings are saved in SQLite.",
        mode_badge_html(),
    )
    show_flash_message("settings_message")

    schema = {
        "confidence_threshold": ("AI Confidence Threshold", float, 0.05, 0.95, 0.05,
                                 "Minimum confidence for a detected object to be counted."),
        "cooldown_seconds": ("Motion Detection Cooldown (seconds)", int, 0, 3600, 1,
                             "Minimum time between two recorded intrusion events."),
        "camera_index": ("Camera Device Index", int, 0, 10, 1,
                         "OpenCV webcam index. 0 is usually the built-in camera."),
    }

    section_title("Detection and Capture")
    with st.form("settings_form"):
        col1, col2 = st.columns(2, gap="large")
        with col1:
            try:
                conf_val = float(settings.get("confidence_threshold", 0.45))
            except (TypeError, ValueError):
                conf_val = 0.45
            conf_val = max(0.05, min(0.95, conf_val))
            confidence = st.slider(
                "AI Confidence Threshold",
                min_value=0.05, max_value=0.95, step=0.05, value=conf_val,
                help="Minimum confidence for a detected object to be counted.",
            )
            try:
                cooldown_val = int(float(settings.get("cooldown_seconds", 10)))
            except (TypeError, ValueError):
                cooldown_val = 10
            cooldown = st.number_input(
                "Motion Detection Cooldown (seconds)",
                min_value=0, max_value=3600, step=1, value=max(0, min(3600, cooldown_val)),
                help="Minimum time between two recorded intrusion events.",
            )
            try:
                cam_val = int(float(settings.get("camera_index", 0)))
            except (TypeError, ValueError):
                cam_val = 0
            camera_index = st.number_input(
                "Camera Device Index",
                min_value=0, max_value=10, step=1, value=max(0, min(10, cam_val)),
                help="OpenCV webcam index. 0 is usually the built-in camera.",
            )
            image_dir = st.text_input(
                "Image Storage Directory",
                value=str(settings.get("image_storage_dir", "captured_images")),
                help="Folder for captured images. Relative to the project root.",
            )
        with col2:
            auto_capture = st.checkbox(
                "Automatic Image Capture",
                value=str(settings.get("auto_capture", "true")).lower() in ("1", "true", "yes", "on"),
                help="Save an image automatically when motion is simulated.",
            )
            simulation_mode = st.checkbox(
                "Simulation Mode",
                value=str(settings.get("simulation_mode", "true")).lower() in ("1", "true", "yes", "on"),
                help="Use the simulated PIR and laptop webcam instead of ESP32 hardware.",
            )
            st.markdown(
                '<div class="sf-sub" style="margin-top:8px">Model path: '
                f'<span class="sf-mono">{esc(str(settings.get("model_path", "")))}</span><br>'
                "Alerts are local only (screen alert and optional sound). "
                "Change the alert sound in the Alert Sound Settings section below.</div>",
                unsafe_allow_html=True,
            )
        submitted = st.form_submit_button("Save Settings", type="primary")

    if submitted:
        image_dir_clean = image_dir.strip() or "captured_images"
        try:
            target_dir = resolve_path(image_dir_clean)
            target_dir.mkdir(parents=True, exist_ok=True)
            if not target_dir.is_dir():
                raise OSError("path is not a directory")
        except OSError as exc:
            flash_message("settings_message", f"Invalid image storage directory: {exc}", "error")
            rerun_app()
        try:
            db.set_setting("confidence_threshold", f"{float(confidence):.2f}")
            db.set_setting("cooldown_seconds", int(cooldown))
            db.set_setting("camera_index", int(camera_index))
            db.set_setting("image_storage_dir", image_dir_clean.replace("\\", "/"))
            db.set_setting("auto_capture", str(bool(auto_capture)).lower())
            db.set_setting("simulation_mode", str(bool(simulation_mode)).lower())
            event_mgr.decision_engine.set_cooldown(float(cooldown))
            # Reconnect the camera if the device index changed while connected.
            if (
                not _is_cloud_deployment()
                and mgr is not None
                and mgr.camera is not None
                and mgr.camera.device_index != int(camera_index)
            ):
                was_monitoring = mgr.is_monitoring()
                mgr.stop_monitoring()
                if was_monitoring:
                    mgr.start_monitoring()
            flash_message("settings_message", "Settings saved successfully.", "success")
        except DatabaseError as exc:
            flash_message("settings_message", f"Could not save settings: {exc}", "error")
        rerun_app()

    if st.button("Reset to Default Settings", key="settings_reset"):
        try:
            for name, value in DEFAULT_SETTINGS.items():
                db.set_setting(name, value)
            for widget_key in (
                "alert_sound_choice", "alert_volume_slider",
                "alert_sound_enabled", "alert_sound_muted",
            ):
                st.session_state.pop(widget_key, None)
            event_mgr.decision_engine.set_cooldown(
                float(DEFAULT_SETTINGS["cooldown_seconds"])
            )
            flash_message("settings_message", "Settings reset to default values.", "success")
        except DatabaseError as exc:
            flash_message("settings_message", f"Reset failed: {exc}", "error")
        rerun_app()

    # ------------------------------------------------------------- AI model
    section_title("AI Inference Status")
    if cloud_mode:
        from backend.colab_client import get_colab_config

        colab_url, colab_key = get_colab_config()
        st.markdown(
            '<div class="sf-card accent-cyan">'
            + _kv_html("Active mode", "Google Colab Cloud AI")
            + _kv_html("COLAB_API_URL configured", "Yes" if bool(colab_url) else "No")
            + _kv_html("COLAB_API_KEY configured", "Yes" if bool(colab_key) else "No")
            + _kv_html("Local PyTorch / YOLO", "Skipped (not initialized in Cloud AI mode)")
            + '<div class="sf-sub" style="margin-top:8px">Cloud AI status is independent of '
            "the local YOLO model. To manage or load local weights, explicitly switch to "
            "<b>Local AI (YOLO)</b> on the <b>AI Detection</b> page.</div></div>",
            unsafe_allow_html=True,
        )
    else:
        detector = mgr.event_manager.detector
        model_status = detector.status()
        st.markdown(
            '<div class="sf-card accent-green">'
            + _kv_html("Active mode", "Local AI (YOLO)")
            + _kv_html("Model file", model_status["model_path"])
            + _kv_html("Model exists on disk", "Yes" if model_status["model_exists"] else "No")
            + _kv_html("Model loaded", "Yes" if model_status["loaded"] else "No")
            + _kv_html("Confidence threshold", f"{model_status['confidence_threshold']:.2f}")
            + (_kv_html("Last error", model_status["error"]) if model_status["error"] else "")
            + '<div class="sf-sub" style="margin-top:8px">The model is downloaded once and stored '
            "locally in models/. After setup, inference works without internet.</div></div>",
            unsafe_allow_html=True,
        )
        model_cols = st.columns([1.3, 1.3, 3])
        with model_cols[0]:
            if st.button("Download / Load Model", key="settings_download_model", width="stretch"):
                with st.spinner("Checking model file (download needs internet once)..."):
                    try:
                        from detection.object_detection import (
                            clear_detector_cache,
                            ensure_model,
                            get_detector,
                        )

                        target = ensure_model(db.get_model_path(), download=True)
                        clear_detector_cache()
                        new_detector = get_detector(
                            target, db.get_float("confidence_threshold", 0.45)
                        )
                        new_detector.load()
                        mgr.event_manager.detector = new_detector
                        if new_detector.is_loaded:
                            flash_message(
                                "settings_message",
                                f"AI model ready: {new_detector.model_name}", "success",
                            )
                        else:
                            flash_message(
                                "settings_message",
                                f"Model found but could not load: {new_detector.error}", "error",
                            )
                    except Exception as exc:
                        flash_message("settings_message", f"Model setup failed: {exc}", "error")
                rerun_app()
        with model_cols[1]:
            if st.button("Reload Model", key="settings_reload_model", width="stretch"):
                if detector.load():
                    flash_message("settings_message", "Model reloaded from local file.", "success")
                else:
                    flash_message(
                        "settings_message",
                        f"Model could not load: {detector.error or 'unknown error'}", "error",
                    )
                rerun_app()

    # ------------------------------------------------------- alert sounds
    section_title("Alert Sound Settings")
    st.markdown(
        '<div class="sf-sub" style="margin-bottom:8px">Choose a pleasant sound for '
        "human and animal alerts. Alerts play only for living beings (people and animals). "
        "Vehicles and other objects never play a sound. Sound files are stored locally in "
        '<span class="sf-mono">assets/sounds/</span>. No internet is used.</div>',
        unsafe_allow_html=True,
    )
    sound_name = resolve_sound_name(settings.get("alert_sound_name", DEFAULT_ALERT_SOUND))
    sound_keys = list(ALERT_SOUNDS.keys())
    try:
        volume_value = int(float(settings.get("alert_volume", 70)))
    except (TypeError, ValueError):
        volume_value = 70
    sound_cols = st.columns([1.25, 1], gap="large")
    with sound_cols[0]:
        selected_sound = st.radio(
            "Alert sound",
            sound_keys,
            index=sound_keys.index(sound_name) if sound_name in sound_keys else 0,
            format_func=lambda key: ALERT_SOUNDS[key]["label"],
            key="alert_sound_choice",
        )
        st.markdown(
            f'<div class="sf-sub">{esc(ALERT_SOUNDS[selected_sound]["description"])}</div>',
            unsafe_allow_html=True,
        )
    with sound_cols[1]:
        alert_volume = st.slider(
            "Alert volume",
            min_value=0, max_value=100, step=5,
            value=max(0, min(100, volume_value)),
            key="alert_volume_slider",
        )
        sound_enabled = st.checkbox(
            "Alert sound on intrusion",
            value=str(settings.get("alert_sound", "true")).lower() in ("1", "true", "yes", "on"),
            help="Play the selected sound when a human or animal is detected.",
            key="alert_sound_enabled",
        )
        alert_muted = st.checkbox(
            "Mute alert sounds",
            value=str(settings.get("alert_muted", "false")).lower() in ("1", "true", "yes", "on"),
            help="Stop all alert sounds. On-screen alerts still show.",
            key="alert_sound_muted",
        )
    st.markdown(
        '<div class="sf-label" style="margin-top:4px">Preview sounds</div>',
        unsafe_allow_html=True,
    )
    for key in sound_keys:
        info = ALERT_SOUNDS[key]
        pv_cols = st.columns([4, 1.2, 1.1], gap="small")
        with pv_cols[0]:
            active = badge("Selected", "green") if key == selected_sound else ""
            st.markdown(
                f'<div style="padding:4px 0"><b>{esc(info["label"])}</b> {active}'
                f'<div class="sf-sub">{esc(info["description"])}</div></div>',
                unsafe_allow_html=True,
            )
        with pv_cols[1]:
            if st.button("Play Preview", key=f"preview_sound_{key}", width="stretch"):
                if int(alert_volume) <= 0:
                    flash_message(
                        "settings_message",
                        "Volume is 0. Increase the volume to hear the preview.",
                        "warning",
                    )
                elif event_mgr.alert_system.preview_sound(key, alert_volume):
                    flash_message(
                        "settings_message",
                        f"Preview playing: {info['label']}.", "success",
                    )
                else:
                    flash_message(
                        "settings_message",
                        "Sound playback is not available on this system. "
                        "On-screen alerts still work.",
                        "warning",
                    )
                rerun_app()
        with pv_cols[2]:
            st.markdown(
                f'<div class="sf-sub" style="padding-top:10px">{esc(info["filename"])}</div>',
                unsafe_allow_html=True,
            )
    if st.button("Save Alert Sound Settings", key="save_sound_settings", type="primary"):
        try:
            db.set_setting("alert_sound_name", selected_sound)
            db.set_setting("alert_volume", int(alert_volume))
            db.set_setting("alert_sound", str(bool(sound_enabled)).lower())
            db.set_setting("alert_muted", str(bool(alert_muted)).lower())
            flash_message(
                "settings_message",
                f"Alert sound saved: {ALERT_SOUNDS[selected_sound]['label']}, "
                f"volume {int(alert_volume)}%"
                + (", muted" if alert_muted else "") + ".",
                "success",
            )
        except DatabaseError as exc:
            flash_message("settings_message", f"Could not save alert sound: {exc}", "error")
        rerun_app()

    # -------------------------------------------------- backend API service
    section_title("Backend API Service (Optional)")
    st.markdown(
        '<div class="sf-sub" style="margin-bottom:8px">By default, SFIDS runs fully offline '
        'in this process. Enable Backend API mode to route AI Detection uploads through '
        '<span class="sf-mono">run_backend.py</span> (or a free Cloudflare Tunnel / hosted instance) '
        'and view registered ESP32-CAM devices.</div>',
        unsafe_allow_html=True,
    )
    use_api_default = _backend_enabled(db)
    api_url_default = str(db.get_setting("backend_api_url", "http://localhost:8000") or "http://localhost:8000")
    api_key_default = str(db.get_setting("backend_api_key", "") or "")
    with st.form("backend_api_form"):
        use_api_input = st.checkbox(
            "Use Backend API for AI Detection",
            value=use_api_default,
            help="When off, images are processed directly in this Streamlit process.",
        )
        b_col1, b_col2 = st.columns([1.6, 1], gap="large")
        with b_col1:
            api_url_input = st.text_input(
                "Backend API URL",
                value=api_url_default,
                help="Example: http://localhost:8000 or https://your-tunnel.trycloudflare.com",
            )
        with b_col2:
            api_key_input = st.text_input(
                "API Key (optional)",
                value=api_key_default,
                type="password",
                help="Must match SFIDS_API_KEY on the backend server (leave blank if auth is disabled).",
            )
        save_api = st.form_submit_button("Save Backend Settings", type="primary")
    if save_api:
        try:
            db.set_setting("use_backend_api", str(bool(use_api_input)).lower())
            db.set_setting("backend_api_url", api_url_input.strip().rstrip("/") or "http://localhost:8000")
            db.set_setting("backend_api_key", api_key_input.strip())
            flash_message("settings_message", "Backend API settings saved.", "success")
        except DatabaseError as exc:
            flash_message("settings_message", f"Could not save backend settings: {exc}", "error")
        rerun_app()

    if st.button("Test Backend Connection", key="settings_test_backend"):
        client = BackendClient(
            base_url=api_url_default,
            api_key=api_key_default,
        )
        ok, data = client.health()
        if not ok:
            st.error(str(data))
        else:
            st.success(
                f"Connected to {data.get('service', 'SFIDS Backend')} v{data.get('version', '?')} — "
                f"DB OK: {data.get('db_ok')}, Model loaded: {data.get('model_loaded')}, "
                f"Auth enabled: {data.get('auth_enabled')}"
            )

    # ------------------------------------------------------------- database
    section_title("Local Database")
    try:
        stats = db.get_stats()
        total_records = stats["total_events"]
    except DatabaseError:
        total_records = 0
    st.markdown(
        '<div class="sf-card accent-cyan">'
        + _kv_html("Database file", str(db.db_path))
        + _kv_html("Stored detection records", total_records)
        + _kv_html("Captured images folder", str(db.get_image_dir()))
        + '</div>',
        unsafe_allow_html=True,
    )
    confirm_clear = st.checkbox(
        "I understand that clearing history deletes all detection records (image files stay on disk)",
        key="settings_confirm_clear",
    )
    if st.button(
        "Clear Detection History", key="settings_clear_history", disabled=not confirm_clear
    ):
        try:
            removed = db.clear_events()
            event_mgr.decision_engine.reset_cooldown()
            flash_message(
                "settings_message",
                f"Deleted {removed} detection record(s). Image files were kept.",
                "success",
            )
        except DatabaseError as exc:
            flash_message("settings_message", f"Clear failed: {exc}", "error")
        rerun_app()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    ensure_directories()
    get_db()
    if "ai_inference_mode" not in st.session_state:
        st.session_state["ai_inference_mode"] = (
            "colab" if is_colab_configured() else "default"
        )
    page = render_sidebar()
    # Keep a fixed container slot so appearing/disappearing global alerts do not
    # shift downstream element indices (which would remount the live camera iframe).
    alert_slot = st.container()
    with alert_slot:
        render_global_alert()
    if page == "Dashboard":
        page_dashboard()
    elif page == "Live Monitoring":
        page_live_monitoring()
    elif page == "AI Detection":
        page_ai_detection()
    elif page == "Detection History":
        page_detection_history()
    elif page == "Hardware Simulation":
        page_hardware_simulation()
    elif page == "Hardware Setup Guide":
        page_hardware_setup()
    elif page == "Settings":
        page_settings()


if __name__ == "__main__":
    main()
