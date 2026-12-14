"""PyMuPDF slide extraction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pymupdf

MAX_PAGES = 500
MAX_PAGE_CHARS = 200_000
MAX_TITLE_CHARS = 200
BULLET_PREFIXES = ("-", "*", "+", "•", "–", "—")


@dataclass(frozen=True)
class Slide:
    page: int
    title: str
    text: str

    def bullets(self) -> list[str]:
        lines = [line.strip() for line in self.text.splitlines() if line.strip()]
        if lines and lines[0] == self.title:
            lines = lines[1:]
        cleaned = []
        for line in lines:
            for prefix in BULLET_PREFIXES:
                if line.startswith(prefix + " "):
                    line = line[len(prefix):].strip()
                    break
            if line:
                cleaned.append(line)
        return cleaned

    def to_dict(self) -> dict:
        return {"page": self.page, "title": self.title, "text": self.text}


def extract_slides(path: str | Path) -> list[Slide]:
    try:
        document = pymupdf.open(str(path))
    except Exception as exc:  # PyMuPDF raises several unrelated types at this boundary
        raise ValueError(f"cannot open PDF: {exc}") from exc
    try:
        if document.needs_pass:
            raise ValueError("PDF is encrypted; decrypt it before ingesting")
        if document.page_count == 0:
            raise ValueError("PDF has no pages")
        if document.page_count > MAX_PAGES:
            raise ValueError(f"PDF exceeds the {MAX_PAGES}-page limit")
        slides: list[Slide] = []
        for index in range(document.page_count):
            text = document.load_page(index).get_text("text").strip()
            if len(text) > MAX_PAGE_CHARS:
                raise ValueError(f"page {index + 1} exceeds {MAX_PAGE_CHARS} characters")
            lines = [line.strip() for line in text.splitlines() if line.strip()]
            title = lines[0][:MAX_TITLE_CHARS] if lines else f"Page {index + 1}"
            slides.append(Slide(page=index + 1, title=title, text=text))
        return slides
    finally:
        document.close()
