# SPEC - scholarvoice-rag

**An offline study workbench for recorded lectures: transcribe with Whisper, extract
slides with PyMuPDF, align speech to slides, and answer questions with real citations.**

## Problem

Students record lectures and receive slide decks, but the two artifacts live apart. A
recording knows *what was said and when*; a deck knows *what was shown*. Search tools
over one ignore the other, and cloud transcription uploads private lecture audio.

`scholarvoice-rag` keeps everything local:

1. faster-whisper (CTranslate2) transcribes audio to timestamped segments;
2. PyMuPDF extracts slide text page by page;
3. a deterministic aligner associates each slide with the transcript windows that
   explain it;
4. BM25 retrieval answers questions against pages and segments with page numbers and
   `mm:ss` timestamps;
5. notes and flashcards are generated from the aligned material, not from an opaque
   model.

## Ingestion

Two sources:

| Source | Reader | Output |
| --- | --- | --- |
| PDF | PyMuPDF `page.get_text("text")` | page number, title (first line), text |
| Audio | faster-whisper `tiny` by default | segments with `start`, `end`, `text` |
| Transcript JSON | stored segments | identical shape, so the rest of the pipeline is testable offline |

The transcript JSON shape:

```json
{"language": "en", "segments": [{"start": 0.0, "end": 6.5, "text": "..."}]}
```

Scanned pages with no extractable text are reported as empty pages, not silently
treated as context. OCR is a non-goal in v0.1.

## Index

The index is a single JSON document:

- `slides`: page rows with title and text;
- `segments`: Whisper segments;
- `notes`: per-slide alignment;
- `cards`: generated flashcards.

Ingestion is deterministic given the same PDF and transcript. Audio ingestion adds
Whisper's own nondeterminism, which is recorded by storing the actual segments in the
index.

## Alignment

For each slide, score every transcript segment with BM25 using the slide text as the
query. Keep the top `ALIGN_TOP_K` segments that clear `ALIGN_MIN_SCORE`, then merge
adjacent windows. The slide gets `evidence` entries (`start`, `end`, `text`, `score`).
Slides with no evidence keep an empty list; the CLI reports how many.

## Retrieval (ask)

Corpus units are PDF pages and transcript segments. BM25 uses `k1=1.5`, `b=0.75`, an
inverted index over Unicode word tokens of length >= 2, and document-length
normalisation. Results carry:

- `kind`: `slide` or `transcript`;
- `citation`: `slides p.3` or `lecture 04:12-04:31`;
- `score`, `title`, `snippet`.

No embeddings and no network. Ranking is reproducible for a fixed index and query.
Ties break by source order so output is stable.

## Notes and cards

`notes` renders Markdown: a slide heading, its extracted bullets, and the aligned
transcript quotes with timestamps. `cards` produces two deterministic card types:

- `definition`: transcript sentences matching `<term> is|are|means|refers to <answer>`,
  with the term as the front and the sentence as the back;
- `slide`: the slide title as the front, the first bullet as the back, tagged with the
  page number.

Cards are deduplicated case-insensitively. This is rule-based study material, not a
language model summary, and the README says so.

## CLI

```text
scholarvoice ingest --pdf deck.pdf [--audio lecture.wav | --transcript t.json] --out index.json
scholarvoice ask index.json "question" [--top 5] [--json]
scholarvoice notes index.json [--out notes.md]
scholarvoice cards index.json [--limit 20] [--json]
scholarvoice demo
```

Exit codes: `0` success, `2` invalid input. `ingest` requires at least one source.

## Non-goals

- No cloud APIs, no telemetry.
- No OCR for scanned slides.
- No LLM-generated prose; notes are extraction plus alignment.
- No speaker diarization.
- No language-specific stemming; BM25 uses the same tokenizer for English and Arabic
  text, which is a documented limitation rather than a claim of multilingual quality.
