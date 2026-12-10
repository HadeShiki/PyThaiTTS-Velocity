# -*- coding: utf-8 -*-
"""SSML-lite support for PyThaiTTS.

Supported subset (anything else is treated as transparent):

* ``<speak>``, ``<p>``, ``<s>``, ``<emphasis>``, ``<voice>``, ``<sub>``,
  ``<say-as>``, ``<lang>`` — transparent wrappers, text kept as-is.
* ``<break time="500ms" />`` / ``<break time="2s" />`` /
  ``<break strength="weak|medium|strong" />`` — real silence inserted
  between segments when synthesizing through ``TTS.tts``; rendered as a
  comma pause when flattened to plain text.
* ``<prosody rate="1.5" | "150%" | "slow" | "fast" volume="+3dB" | "-2dB"
  | "50%">`` — ``rate`` maps to the backend speed multiplier and
  ``volume`` to a gain in dB. ``pitch`` is parsed but unsupported by the
  Kokoro backends and ignored.

Parsing is regex-based and tolerant of fragments (no single root element,
bare ``<break/>`` tags, unknown elements).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Dict, List

__all__ = ["Segment", "is_ssml", "parse_ssml", "strip_ssml"]

_TAG_SPLIT = re.compile(r"(<[^>]+>)")
_TAG_NAME = re.compile(r"<\s*(/?)\s*([A-Za-z][\w\-]*)")
_ATTR = re.compile(
    r"""([A-Za-z_][\w\-]*)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+))"""
)

_SSML_HINT = re.compile(r"<\s*(speak|prosody|break|emphasis|say-as|sub)\b", re.IGNORECASE)

_BREAK_STRENGTH_MS = {"weak": 200.0, "medium": 500.0, "strong": 1000.0}
_RATE_WORDS = {"x-slow": 0.6, "slow": 0.8, "medium": 1.0, "fast": 1.3, "x-fast": 1.6}


@dataclass
class Segment:
    """One speakable run with its prosody controls."""

    text: str
    speed: float = 1.0
    gain_db: float = 0.0
    pause_before_ms: float = 0.0


def is_ssml(text: str) -> bool:
    return bool(text) and bool(_SSML_HINT.search(text))


def _parse_attrs(tag: str) -> Dict[str, str]:
    attrs: Dict[str, str] = {}
    for match in _ATTR.finditer(tag):
        value = match.group(2) or match.group(3) or match.group(4) or ""
        attrs[match.group(1).lower()] = value.strip()
    return attrs


def _parse_rate(value: str) -> float:
    value = value.strip().lower()
    if value in _RATE_WORDS:
        return _RATE_WORDS[value]
    try:
        if value.endswith("%"):
            return float(value[:-1]) / 100.0
        return float(value)
    except ValueError:
        return 1.0


def _parse_volume_db(value: str) -> float:
    value = value.strip().lower()
    if value in ("", "medium", "default"):
        return 0.0
    if value == "loud":
        return 6.0
    if value == "silent":
        return -60.0
    if value == "x-loud":
        return 12.0
    if value == "x-soft":
        return -12.0
    if value == "soft":
        return -6.0
    try:
        if value.endswith("%"):
            percent = float(value[:-1])
            return 20.0 * math.log10(percent / 100.0) if percent > 0 else -60.0
        return float(value.replace("db", "").strip())
    except ValueError:
        return 0.0


def _parse_break_ms(attrs: Dict[str, str]) -> float:
    time = attrs.get("time", "").strip().lower()
    if time:
        try:
            if time.endswith("ms"):
                return float(time[:-2])
            if time.endswith("s"):
                return float(time[:-1]) * 1000.0
            return float(time)
        except ValueError:
            pass
    return _BREAK_STRENGTH_MS.get(attrs.get("strength", "").strip().lower(), 500.0)


def parse_ssml(text: str) -> List[Segment]:
    """Parse SSML-lite markup into speakable segments."""
    segments: List[Segment] = []
    # Stack entries: (tag, speed_multiplier, gain_db)
    stack: List = [("speak", 1.0, 0.0)]
    pending_pause_ms = 0.0

    def current_prosody():
        return stack[-1][1], stack[-1][2]

    def emit(raw: str):
        nonlocal pending_pause_ms
        chunk = raw.strip()
        if not chunk:
            return
        speed, gain_db = current_prosody()
        can_merge = (
            bool(segments)
            and pending_pause_ms == 0.0
            and segments[-1].speed == speed
            and segments[-1].gain_db == gain_db
        )
        if can_merge:
            previous = segments[-1].text
            if previous and not previous.endswith(" "):
                segments[-1].text = previous + " " + chunk
            else:
                segments[-1].text = previous + chunk
            return
        segments.append(
            Segment(
                text=chunk,
                speed=speed,
                gain_db=gain_db,
                pause_before_ms=pending_pause_ms,
            )
        )
        pending_pause_ms = 0.0

    for token in _TAG_SPLIT.split(text):
        if not token:
            continue
        if not (token.startswith("<") and token.endswith(">")):
            emit(token)
            continue
        name_match = _TAG_NAME.match(token)
        if not name_match:
            continue
        closing = name_match.group(1) == "/"
        name = name_match.group(2).lower()
        self_closing = token.rstrip().endswith("/>")

        if name == "break":
            if not closing:
                pending_pause_ms += _parse_break_ms(_parse_attrs(token))
            continue
        if name == "prosody":
            if closing:
                if len(stack) > 1:
                    stack.pop()
                continue
            attrs = _parse_attrs(token)
            base_speed, base_gain = current_prosody()
            speed = base_speed * _parse_rate(attrs["rate"]) if "rate" in attrs else base_speed
            gain = base_gain + _parse_volume_db(attrs["volume"]) if "volume" in attrs else base_gain
            if not self_closing:
                stack.append(("prosody", speed, gain))
            continue
        # Transparent wrappers (speak/p/s/emphasis/voice/sub/say-as/lang/...)
        if closing:
            # Pop back to the matching open tag if present (tolerant nesting).
            for idx in range(len(stack) - 1, 0, -1):
                if stack[idx][0] == name:
                    del stack[idx:]
                    break
        elif not self_closing:
            speed, gain = current_prosody()
            stack.append((name, speed, gain))

    return [seg for seg in segments if seg.text or seg.pause_before_ms > 0]


def strip_ssml(text: str) -> str:
    """Flatten SSML-lite to plain text; breaks become comma pauses."""
    parts = []
    for segment in parse_ssml(text):
        if segment.pause_before_ms >= 150 and parts:
            parts.append(", ")
        elif parts and not parts[-1].endswith((" ", ", ")):
            parts.append(" ")
        parts.append(segment.text)
    return "".join(parts).strip()
