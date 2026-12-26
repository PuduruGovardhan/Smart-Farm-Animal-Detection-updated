"""Client for the remote Google Colab YOLOv8 Flask AI server.

Reads ``COLAB_API_URL`` and ``COLAB_API_KEY`` from Streamlit secrets first,
falling back to environment variables. Never hardcodes, persists, logs, or
returns the API key in error messages.

Expected Flask API contract:
  POST {COLAB_API_URL}/detect
  Header: X-API-Key: <COLAB_API_KEY>
  Multipart form field: image=<file bytes>
  JSON response:
    {
      "success": true,
      "count": 1,
      "image_width": 640,
      "image_height": 480,
      "detections": [
        {
          "animal": "cow",
          "class_name": "cow",
          "confidence": 0.92,
          "bbox": {"x1": 100, "y1": 80, "x2": 320, "y2": 360}
        }
      ]
    }
"""
from __future__ import annotations

import os
from typing import Any

import requests

from detection.classification import CATEGORY_ANIMAL, CATEGORY_HUMAN, classify_label

DEFAULT_CONNECT_TIMEOUT = 10.0
DEFAULT_READ_TIMEOUT = 60.0
SECRET_URL_KEY = "COLAB_API_URL"
SECRET_API_KEY = "COLAB_API_KEY"


def _read_secret(name: str) -> str:
    """Read a secret from Streamlit secrets first, then environment variables."""
    try:
        import streamlit as st

        if hasattr(st, "secrets"):
            value = st.secrets.get(name, "")
            if value is not None and str(value).strip():
                return str(value).strip()
    except Exception:
        # Missing secrets.toml or bare-mode execution: fall back to env vars.
        pass
    return str(os.getenv(name, "") or "").strip()


def get_colab_config() -> tuple[str, str]:
    """Return ``(api_base_url, api_key)`` from secrets or environment variables."""
    url = _read_secret(SECRET_URL_KEY).rstrip("/")
    api_key = _read_secret(SECRET_API_KEY)
    return url, api_key


def is_colab_configured() -> bool:
    """Return True when both ``COLAB_API_URL`` and ``COLAB_API_KEY`` are set."""
    url, api_key = get_colab_config()
    return bool(url and api_key)


def _redact(text: str, secret: str) -> str:
    """Ensure the API key never leaks into an error string."""
    if not text:
        return ""
    if secret and secret in text:
        return text.replace(secret, "[REDACTED]")
    return text


def _detect_content_type(filename: str) -> str:
    lower = (filename or "").lower()
    if lower.endswith(".png"):
        return "image/png"
    if lower.endswith(".webp"):
        return "image/webp"
    if lower.endswith(".bmp"):
        return "image/bmp"
    return "image/jpeg"


def _parse_dimension(value: Any) -> int | None:
    """Parse a positive image width/height value, or return None."""
    if value is None or isinstance(value, bool):
        return None
    try:
        dim = int(round(float(value)))
    except (TypeError, ValueError):
        return None
    return dim if dim > 0 else None


def _parse_bbox(raw_bbox: Any) -> dict[str, float] | None:
    """Parse a bbox dict ({x1, y1, x2, y2}) or 4-element sequence."""
    if isinstance(raw_bbox, dict):
        keys = ("x1", "y1", "x2", "y2")
        if not all(k in raw_bbox for k in keys):
            return None
        vals = [raw_bbox[k] for k in keys]
    elif isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) == 4:
        vals = list(raw_bbox)
    else:
        return None

    try:
        x1, y1, x2, y2 = [float(v) for v in vals]
    except (TypeError, ValueError):
        return None
    if x2 <= x1 or y2 <= y1:
        return None
    return {
        "x1": round(x1, 2),
        "y1": round(y1, 2),
        "x2": round(x2, 2),
        "y2": round(y2, 2),
    }


def _normalize_detections(
    raw_detections: Any,
    *,
    image_width: int | None = None,
    image_height: int | None = None,
) -> list[dict[str, Any]]:
    """Convert Colab Flask detections into SFIDS detection dicts.

    Preserves ``animal``, ``class_name``, ``confidence``, ``bbox``
    (``{x1, y1, x2, y2}`` when provided), ``image_width`` and ``image_height``.
    Never labels a person as an animal.
    """
    if not isinstance(raw_detections, list):
        return []
    normalized: list[dict[str, Any]] = []
    for item in raw_detections:
        if not isinstance(item, dict):
            continue
        raw_class = str(item.get("class_name", "") or "").strip().lower()
        raw_animal = str(item.get("animal", "") or "").strip().lower()
        class_name = raw_class or raw_animal
        if not class_name:
            continue

        category = classify_label(class_name)
        if category == CATEGORY_HUMAN:
            # Never label a person as an animal even if the server filled `animal`.
            animal = ""
        elif raw_animal and classify_label(raw_animal) != CATEGORY_HUMAN:
            animal = raw_animal
        elif category == CATEGORY_ANIMAL:
            animal = class_name
        else:
            animal = ""

        try:
            confidence = float(item.get("confidence", 0.0))
        except (TypeError, ValueError):
            confidence = 0.0
        confidence = max(0.0, min(1.0, confidence))

        bbox = _parse_bbox(item.get("bbox"))
        det_w = _parse_dimension(item.get("image_width")) or image_width
        det_h = _parse_dimension(item.get("image_height")) or image_height

        entry: dict[str, Any] = {
            "animal": animal,
            "class_name": class_name,
            "class_id": -1,
            "confidence": round(confidence, 4),
            "bbox": bbox,
            "category": category,
            "image_width": det_w,
            "image_height": det_h,
        }
        normalized.append(entry)
    return normalized


class ColabCloudClient:
    """HTTP client for the Google Colab YOLOv8 Flask API (``POST /detect``)."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        connect_timeout: float = DEFAULT_CONNECT_TIMEOUT,
        read_timeout: float = DEFAULT_READ_TIMEOUT,
    ) -> None:
        env_url, env_key = get_colab_config()
        raw_url = env_url if base_url is None else str(base_url).strip()
        self.base_url = raw_url.rstrip("/")
        self._api_key = env_key if api_key is None else str(api_key).strip()
        self.connect_timeout = float(connect_timeout)
        self.read_timeout = float(read_timeout)

    @property
    def is_configured(self) -> bool:
        return bool(self.base_url and self._api_key)

    def _endpoint(self) -> str:
        return f"{self.base_url}/detect"

    def detect_image_bytes(
        self,
        data: bytes,
        *,
        filename: str = "capture.jpg",
    ) -> dict[str, Any]:
        """POST image bytes to ``/detect`` with ``X-API-Key`` header.

        Never raises and never includes the API key in returned strings.
        """
        if not data:
            return self._failure("No image data available to send to Google Colab Cloud AI.")
        if not self.base_url:
            return self._failure(
                "Google Colab Cloud AI URL is not configured. "
                "Set COLAB_API_URL in Streamlit secrets or environment variables."
            )
        if not self._api_key:
            return self._failure(
                "Google Colab Cloud AI API key is not configured. "
                "Set COLAB_API_KEY in Streamlit secrets or environment variables."
            )
        if not self.base_url.lower().startswith(("http://", "https://")):
            return self._failure(
                "COLAB_API_URL must start with http:// or https://."
            )

        content_type = _detect_content_type(filename)
        headers = {"X-API-Key": self._api_key}
        files = {"image": (filename or "capture.jpg", data, content_type)}

        try:
            resp = requests.post(
                self._endpoint(),
                headers=headers,
                files=files,
                timeout=(self.connect_timeout, self.read_timeout),
            )
        except requests.exceptions.ConnectTimeout:
            return self._failure(
                "Timed out connecting to Google Colab Cloud AI. "
                "Check your internet connection and verify the Colab server is running."
            )
        except requests.exceptions.ReadTimeout:
            return self._failure(
                "Google Colab Cloud AI took too long to respond. "
                "The Colab notebook may be busy, sleeping, or disconnected."
            )
        except requests.exceptions.SSLError:
            return self._failure(
                "Secure connection (SSL/TLS) to Google Colab Cloud AI failed. "
                "Check the tunnel URL and try again."
            )
        except requests.exceptions.ConnectionError:
            return self._failure(
                "Could not connect to Google Colab Cloud AI. "
                "Check your internet connection, confirm Colab is running, "
                "and verify COLAB_API_URL is up to date."
            )
        except requests.exceptions.RequestException as exc:
            return self._failure(
                f"Cloud request failed: {_redact(str(exc), self._api_key)}"
            )

        if resp.status_code in (401, 403):
            return self._failure(
                f"Cloud API authentication failed (HTTP {resp.status_code}). "
                "Check COLAB_API_KEY in Streamlit secrets or environment variables."
            )
        if resp.status_code == 404:
            return self._failure(
                "Cloud endpoint /detect was not found (HTTP 404). "
                "Verify COLAB_API_URL points to the base URL of your Colab Flask server."
            )
        if resp.status_code >= 500:
            return self._failure(
                f"Google Colab Cloud AI returned a server error (HTTP {resp.status_code}). "
                "Check the Colab notebook logs or restart the server."
            )

        try:
            body = resp.json()
        except ValueError:
            return self._failure(
                f"Google Colab Cloud AI returned an invalid non-JSON response "
                f"(HTTP {resp.status_code}). The Colab tunnel may have disconnected."
            )

        if not isinstance(body, dict):
            return self._failure("Google Colab Cloud AI returned an unexpected response format.")

        if resp.status_code >= 400:
            err = body.get("error") or body.get("message") or f"HTTP {resp.status_code}"
            return self._failure(
                f"Cloud detection request failed: {_redact(str(err), self._api_key)}"
            )

        if not body.get("success", False):
            err = body.get("error") or body.get("message") or "Cloud API reported failure."
            return self._failure(_redact(str(err), self._api_key))

        image_width = _parse_dimension(body.get("image_width"))
        image_height = _parse_dimension(body.get("image_height"))
        detections = _normalize_detections(
            body.get("detections"),
            image_width=image_width,
            image_height=image_height,
        )
        raw_count = body.get("count")
        try:
            count = int(raw_count) if raw_count is not None else len(detections)
        except (TypeError, ValueError):
            count = len(detections)
        if count < 0:
            count = len(detections)

        return {
            "success": True,
            "error": None,
            "count": count,
            "detections": detections,
            "image_width": image_width,
            "image_height": image_height,
        }

    @staticmethod
    def _failure(message: str) -> dict[str, Any]:
        return {
            "success": False,
            "error": message,
            "count": 0,
            "detections": [],
            "image_width": None,
            "image_height": None,
        }
