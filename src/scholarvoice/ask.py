"""Citation-bearing retrieval over an ingested index."""

from __future__ import annotations

from scholarvoice.retrieval import BM25, matched_terms
from scholarvoice.transcript import format_timestamp

MAX_TOP = 25
SNIPPET_CHARS = 280


def _snippet(text: str) -> str:
    flattened = " ".join(text.split())
    if len(flattened) <= SNIPPET_CHARS:
        return flattened
    return flattened[: SNIPPET_CHARS - 3].rstrip() + "..."


def ask(index: dict, query: str, top: int = 5) -> list[dict]:
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    if isinstance(top, bool) or not isinstance(top, int) or not 1 <= top <= MAX_TOP:
        raise ValueError(f"top must be between 1 and {MAX_TOP}")

    units: list[dict] = []
    for row in index.get("slides", []):
        title = str(row.get("title") or f"Page {row.get('page')}")
        units.append({
            "kind": "slide",
            "citation": f"slides p.{row.get('page')}",
            "title": title,
            "text": str(row.get("text") or title),
            "start": None,
            "end": None,
        })
    for row in index.get("segments", []):
        start = float(row.get("start", 0.0))
        end = float(row.get("end", 0.0))
        citation = f"lecture {format_timestamp(start)}-{format_timestamp(end)}"
        units.append({
            "kind": "transcript",
            "citation": citation,
            "title": "Transcript segment",
            "text": str(row.get("text", "")),
            "start": start,
            "end": end,
        })
    if not units:
        return []

    scores = BM25([unit["text"] for unit in units]).scores(query)
    ranked = sorted(range(len(units)), key=lambda index: (-scores[index], index))
    results: list[dict] = []
    for position in ranked:
        if scores[position] <= 0:
            continue
        unit = units[position]
        results.append({
            "kind": unit["kind"],
            "citation": unit["citation"],
            "title": unit["title"],
            "score": scores[position],
            "start": unit["start"],
            "end": unit["end"],
            "matched_terms": matched_terms(query, unit["text"]),
            "snippet": _snippet(unit["text"]),
        })
        if len(results) == top:
            break
    return results
