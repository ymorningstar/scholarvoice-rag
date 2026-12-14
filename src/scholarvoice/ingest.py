"""Align slides with transcript windows and build the study index."""

from __future__ import annotations

import json
from pathlib import Path

from scholarvoice.cards import build_cards
from scholarvoice.retrieval import BM25
from scholarvoice.slides import Slide
from scholarvoice.transcript import Segment, Transcript, format_timestamp

INDEX_VERSION = 1
ALIGN_TOP_K = 3


def align_slides(slides: list[Slide], segments: list[Segment]) -> list[dict]:
    notes: list[dict] = []
    if not slides:
        return notes
    if not segments:
        for slide in slides:
            notes.append({"page": slide.page, "title": slide.title, "evidence": []})
        return notes

    bm25 = BM25([segment.text for segment in segments])
    for slide in slides:
        # Repeating the title makes it a stronger alignment signal than a
        # generic bullet word, which is what a human skimming a deck expects.
        query = " ".join([slide.title, slide.title, *slide.bullets()])
        scores = bm25.scores(query)
        ranked = sorted(range(len(scores)), key=lambda index: (-scores[index], index))
        chosen = sorted(index for index in ranked[:ALIGN_TOP_K] if scores[index] > 0)
        groups: list[list[int]] = []
        for index in chosen:
            if groups and index == groups[-1][-1] + 1:
                groups[-1].append(index)
            else:
                groups.append([index])

        evidence: list[dict] = []
        for group in groups:
            first = segments[group[0]]
            last = segments[group[-1]]
            evidence.append({
                "start": round(first.start, 3),
                "end": round(last.end, 3),
                "text": " ".join(segments[index].text for index in group),
                "score": round(sum(scores[index] for index in group) / len(group), 4),
                "citation": f"lecture {format_timestamp(first.start)}-{format_timestamp(last.end)}",
            })
        notes.append({"page": slide.page, "title": slide.title, "evidence": evidence})
    return notes


def build_index(
    slides: list[Slide],
    transcript: Transcript | None,
    metadata: dict | None = None,
) -> dict:
    segments = (
        [Segment(start=segment.start, end=segment.end, text=segment.text.strip())
         for segment in transcript.segments]
        if transcript is not None
        else []
    )
    return {
        "version": INDEX_VERSION,
        "metadata": metadata or {},
        "duration": round(transcript.duration, 3) if transcript is not None else 0.0,
        "slides": [slide.to_dict() for slide in slides],
        "segments": [segment.to_dict() for segment in segments],
        "notes": align_slides(slides, segments),
        "cards": build_cards(slides, segments),
    }


def save_index(index: dict, path: str | Path) -> None:
    Path(path).write_text(
        json.dumps(index, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def load_index(path: str | Path) -> dict:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"index is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("index must be a JSON object")
    if payload.get("version") != INDEX_VERSION:
        raise ValueError(f"unsupported index version: {payload.get('version')!r}")
    for key in ("slides", "segments", "notes", "cards"):
        if not isinstance(payload.get(key), list):
            raise ValueError(f"index.{key} must be a list")
    for row in payload["slides"]:
        if (
            not isinstance(row, dict)
            or not isinstance(row.get("page"), int)
            or isinstance(row.get("page"), bool)
        ):
            raise ValueError("index.slides rows need an integer page")
    for row in payload["segments"]:
        if not isinstance(row, dict) or not isinstance(row.get("text"), str):
            raise ValueError("index.segments rows need text")
    return payload
