"""Rule-based flashcards: definitions from speech, key points from slides."""

from __future__ import annotations

import re

from scholarvoice.slides import Slide
from scholarvoice.transcript import Segment, format_timestamp

SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
DEFINITION_RE = re.compile(
    r"(?P<term>[A-Z][A-Za-z0-9 +/&'\-]{1,60}?)\s+(?:is|are|means|refers to)\s+"
    r"(?P<answer>[^.;]{15,240})",
    re.UNICODE,
)
ARTICLE_RE = re.compile(r"^(?:a|an|the)\s+", re.IGNORECASE)
STOPWORDS = {
    "if", "when", "because", "today", "most", "think", "use", "this", "that",
    "these", "those", "there", "it", "so", "then", "but", "and", "or",
}
MAX_CARDS = 200
MAX_TERM_WORDS = 5


def _definition_cards(segments: list[Segment]) -> list[dict]:
    cards: list[dict] = []
    for segment in segments:
        for sentence in SENTENCE_SPLIT.split(segment.text):
            match = DEFINITION_RE.search(sentence)
            if match is None:
                continue
            term = ARTICLE_RE.sub("", match.group("term")).strip()
            words = term.split()
            if len(term) < 3 or len(words) > MAX_TERM_WORDS or words[0].lower() in STOPWORDS:
                continue
            cards.append({
                "kind": "definition",
                "front": f'What does "{term}" mean?',
                "back": sentence.strip(),
                "citation": f"lecture {format_timestamp(segment.start)}-{format_timestamp(segment.end)}",
            })
    return cards


def _slide_cards(slides: list[Slide]) -> list[dict]:
    cards: list[dict] = []
    for slide in slides:
        bullets = slide.bullets()
        if not bullets:
            continue
        cards.append({
            "kind": "slide",
            "front": f'What are the key points of "{slide.title}"?',
            "back": "; ".join(bullets[:4]),
            "citation": f"slides p.{slide.page}",
        })
    return cards


def build_cards(slides: list[Slide], segments: list[Segment]) -> list[dict]:
    cards = _definition_cards(segments) + _slide_cards(slides)
    deduped: list[dict] = []
    seen: set[str] = set()
    for card in cards:
        key = card["front"].strip().lower()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(card)
    return deduped[:MAX_CARDS]
