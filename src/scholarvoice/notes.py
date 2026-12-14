"""Markdown study notes from the aligned index."""

from __future__ import annotations

from scholarvoice.slides import Slide
from scholarvoice.transcript import format_timestamp


def render_notes(index: dict) -> str:
    slides = {row["page"]: row for row in index.get("slides", [])}
    lines: list[str] = ["# Lecture notes", ""]
    duration = index.get("duration") or 0
    lines.append(
        f"{len(slides)} slides | {len(index.get('segments', []))} transcript segments | "
        f"{format_timestamp(float(duration))} of audio"
    )
    lines.append("")

    for note in index.get("notes", []):
        page = note.get("page")
        title = note.get("title") or f"Page {page}"
        lines.append(f"## Slide {page}: {title}")
        lines.append("")
        source = slides.get(page)
        if source is not None:
            slide = Slide(page=int(page), title=str(title), text=str(source.get("text", "")))
            bullets = slide.bullets()
            if bullets:
                lines.extend(f"- {bullet}" for bullet in bullets)
                lines.append("")
        evidence = note.get("evidence", [])
        if evidence:
            for item in evidence:
                citation = item.get("citation") or (
                    f"lecture {format_timestamp(float(item.get('start', 0)))}-"
                    f"{format_timestamp(float(item.get('end', 0)))}"
                )
                lines.append(f"> {item.get('text', '').strip()}")
                lines.append(f"> - {citation} (BM25 {item.get('score', 0):.2f})")
                lines.append("")
        else:
            lines.append("_No transcript evidence matched this slide._")
            lines.append("")

    definitions = [card for card in index.get("cards", []) if card.get("kind") == "definition"]
    if definitions:
        lines.append("## Glossary from the recording")
        lines.append("")
        for card in definitions:
            lines.append(f"- {card.get('back', '')} ({card.get('citation', '')})")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"
