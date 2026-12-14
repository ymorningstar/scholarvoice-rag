"""Transcript segments, JSON storage, and timestamp formatting."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

MAX_SEGMENTS = 100_000
MAX_TEXT_CHARS = 20_000


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    text: str

    def to_dict(self) -> dict:
        return {"start": round(self.start, 3), "end": round(self.end, 3), "text": self.text}


@dataclass
class Transcript:
    language: str
    duration: float
    segments: list[Segment] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "language": self.language,
            "duration": round(self.duration, 3),
            "segments": [segment.to_dict() for segment in self.segments],
        }


def format_timestamp(seconds: float) -> str:
    total = max(0, int(seconds))
    minutes, secs = divmod(total, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def parse_transcript(payload) -> Transcript:
    if not isinstance(payload, dict):
        raise ValueError("transcript must be a JSON object")
    segments = payload.get("segments")
    if not isinstance(segments, list):
        raise ValueError("transcript.segments must be a list")
    if len(segments) > MAX_SEGMENTS:
        raise ValueError(f"transcript exceeds {MAX_SEGMENTS} segments")
    language = payload.get("language", "unknown")
    if not isinstance(language, str):
        raise ValueError("transcript.language must be a string")
    parsed: list[Segment] = []
    previous_end = 0.0
    for index, row in enumerate(segments):
        if not isinstance(row, dict):
            raise ValueError(f"segment {index} must be an object")
        start = row.get("start")
        end = row.get("end")
        text = row.get("text")
        if (
            isinstance(start, bool)
            or isinstance(end, bool)
            or not isinstance(start, (int, float))
            or not isinstance(end, (int, float))
        ):
            raise ValueError(f"segment {index} needs numeric start and end")
        if end < start or start < 0:
            raise ValueError(f"segment {index} has an invalid time range")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"segment {index} needs non-empty text")
        if len(text) > MAX_TEXT_CHARS:
            raise ValueError(f"segment {index} text exceeds {MAX_TEXT_CHARS} characters")
        if start < previous_end - 1e-6:
            raise ValueError(f"segment {index} overlaps the previous segment")
        previous_end = end
        parsed.append(Segment(start=float(start), end=float(end), text=text.strip()))
    duration = payload.get("duration")
    if not isinstance(duration, (int, float)) or duration < 0:
        duration = max((segment.end for segment in parsed), default=0.0)
    return Transcript(language=language, duration=float(duration), segments=parsed)


def load_transcript(path: str | Path) -> Transcript:
    text = Path(path).read_text(encoding="utf-8")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"transcript is not valid JSON: {exc}") from exc
    return parse_transcript(payload)


def save_transcript(transcript: Transcript, path: str | Path) -> None:
    Path(path).write_text(
        json.dumps(transcript.to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
