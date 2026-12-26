"""Local alert system: on-screen alerts (shown by the UI) and optional sound.

No cloud or internet notifications are used. Sound playback uses the Windows
``winsound`` module when available and silently skips otherwise.

Alerts are for living beings only: HUMAN, ANIMAL and MIXED events. Vehicles
and other non-living objects never play a sound.
"""
from __future__ import annotations

import array
import sys
import wave
from datetime import datetime
from pathlib import Path
from typing import Any

from utils.config import (
    ALERT_SOUNDS,
    SOUNDS_DIR,
    get_alert_sound_path,
    resolve_sound_name,
)

try:  # Windows only
    import winsound  # type: ignore
except ImportError:  # pragma: no cover - non-Windows
    winsound = None

# Event types that belong to living beings.
LIVING_EVENT_TYPES = ("HUMAN_INTRUSION", "ANIMAL_INTRUSION", "MIXED_INTRUSION")
VOLUME_CACHE_DIR = SOUNDS_DIR / ".volume_cache"


def clamp_volume(volume: Any) -> int:
    """Return an integer volume between 0 and 100."""
    try:
        value = int(round(float(volume)))
    except (TypeError, ValueError):
        return 100
    return max(0, min(100, value))


def scaled_sound_path(sound_name: str | None = None, volume: Any = 100) -> Path:
    """Return a WAV path whose loudness matches ``volume`` (0-100).

    The original WAV file is never changed. A cached, quieter copy is written
    to ``assets/sounds/.volume_cache/`` the first time it is needed.
    """
    source = get_alert_sound_path(resolve_sound_name(sound_name))
    level = clamp_volume(volume)
    if level >= 100 or not source.exists():
        return source
    VOLUME_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    target = VOLUME_CACHE_DIR / f"{source.stem}_v{level}.wav"
    if target.exists():
        return target
    try:
        with wave.open(str(source), "rb") as reader:
            params = reader.getparams()
            raw = reader.readframes(reader.getnframes())
        samples = array.array("h")
        samples.frombytes(raw)
        if sys.byteorder == "big":  # WAV files are little-endian
            samples.byteswap()
        factor = level / 100.0
        scaled = array.array("h", (int(sample * factor) for sample in samples))
        if sys.byteorder == "big":
            scaled.byteswap()
        with wave.open(str(target), "wb") as writer:
            writer.setparams(params)
            writer.writeframes(scaled.tobytes())
        return target
    except (OSError, wave.Error, ValueError):
        return source


class LocalAlertSystem:
    """Creates alert data for the UI and plays an optional local sound."""

    def __init__(self, sound_path: str | Path | None = None) -> None:
        self.sound_path = Path(sound_path) if sound_path else get_alert_sound_path()

    def play_sound(
        self,
        sound_name: str | None = None,
        volume: Any = 100,
        muted: bool = False,
    ) -> bool:
        """Play a built-in alert sound (async, non-blocking).

        Returns True if playback started. No sound plays when muted, when the
        volume is 0, or when Windows sound playback is not available.
        """
        if muted:
            return False
        if winsound is None:
            return False
        level = clamp_volume(volume)
        if level <= 0:
            return False
        try:
            if sound_name and sound_name in ALERT_SOUNDS:
                path = scaled_sound_path(sound_name, level)
            else:
                path = self.sound_path
            if Path(path).exists():
                winsound.PlaySound(
                    str(path),
                    winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT,
                )
            elif sound_name:
                target = get_alert_sound_path(resolve_sound_name(sound_name))
                winsound.PlaySound(
                    str(target),
                    winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT,
                )
            else:
                winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)
            return True
        except Exception:
            return False

    def preview_sound(self, sound_name: str, volume: Any = 100) -> bool:
        """Play a sound for the Settings preview, even when alerts are muted."""
        return self.play_sound(sound_name=sound_name, volume=volume, muted=False)

    @staticmethod
    def _extract_animal_name(decision: dict[str, Any]) -> str:
        """Return animal label summary without ever labeling a person as an animal."""
        if int(decision.get("animal_count", 0)) <= 0:
            return ""
        raw_labels = decision.get("labels") or []
        from detection.classification import CATEGORY_HUMAN, classify_label

        animal_labels = [
            str(lbl).strip().replace("_", " ").title()
            for lbl in raw_labels
            if str(lbl).strip() and classify_label(str(lbl)) != CATEGORY_HUMAN
        ]
        if animal_labels:
            return ", ".join(animal_labels)
        return str(decision.get("object_class", "") or "").strip()

    @staticmethod
    def build_alert(
        decision: dict[str, Any],
        timestamp: str | None = None,
        event_id: int | None = None,
    ) -> dict[str, Any] | None:
        """Return alert details for a living-being intrusion, or None."""
        if not decision or not decision.get("is_intrusion"):
            return None
        event_type = str(decision.get("event_type", ""))
        if event_type not in LIVING_EVENT_TYPES:
            return None
        try:
            conf_val = float(decision.get("confidence", 0.0))
        except (TypeError, ValueError):
            conf_val = 0.0
        conf_val = max(0.0, min(1.0, conf_val))

        event_id_int: int | None = None
        if event_id is not None and not isinstance(event_id, bool):
            try:
                parsed = int(event_id)
                if parsed > 0:
                    event_id_int = parsed
            except (TypeError, ValueError):
                event_id_int = None

        return {
            "event_id": event_id_int,
            "timestamp": timestamp or datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "event_type": event_type,
            "status": decision.get("detection_status", ""),
            "category": decision.get("detection_status", ""),
            "message": decision.get("message", ""),
            "animal_name": LocalAlertSystem._extract_animal_name(decision),
            "confidence": round(conf_val, 4),
            "confidence_pct": round(conf_val * 100.0, 1),
            "human_count": int(decision.get("human_count", 0)),
            "animal_count": int(decision.get("animal_count", 0)),
            "object_count": int(decision.get("object_count", 0)),
            "object_class": decision.get("object_class", ""),
            "alert_level": decision.get("alert_level", "NONE"),
        }

    def trigger(
        self,
        decision: dict[str, Any],
        sound_enabled: bool = True,
        timestamp: str | None = None,
        sound_name: str | None = None,
        volume: Any = 100,
        muted: bool = False,
        event_id: int | None = None,
    ) -> dict[str, Any]:
        """Build an alert and play the selected sound if enabled.

        Returns ``{"alert": dict|None, "sound_played": bool}``. Never raises.
        """
        alert = self.build_alert(decision, timestamp, event_id=event_id)
        sound_played = False
        if alert is not None and sound_enabled and not muted:
            sound_played = self.play_sound(
                sound_name=sound_name, volume=volume, muted=False
            )
        return {"alert": alert, "sound_played": sound_played}
