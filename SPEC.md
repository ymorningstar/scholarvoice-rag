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
| Audio | PCM WAV decoder + faster-whisper `tiny` by default | segments with `start`, `end`, `text` |
| Transcript JSON | stored segments | identical shape, so the rest of the pipeline is testable offline |

Audio decoding is read with the standard library `wave` module (8/16/32-bit PCM,
any sample rate, mono or stereo, resampled to 16 kHz float32) and passed to Whisper as
an array. Compressed formats are rejected with a clear error; this avoids depending on
a PyAV decode path that can drift between `faster-whisper` and `av` releases.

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

For each slide, build a BM25 query from `title + title + bullets` (repeating the title
weights it above generic bullet words), score every transcript segment, keep the top
`ALIGN_TOP_K` segments with positive scores, then merge adjacent windows. The slide gets
`evidence` entries (`start`, `end`, `text`, `score`, `citation`). Slides with no evidence
keep an empty list; the CLI reports how many aligned.

## Retrieval (ask)

Corpus units are PDF pages and transcript segments. BM25 uses `k1=1.5`, `b=0.75`, an
inverted index over Unicode word tokens of length >= 2, and document-length
normalisation. Results carry:

- `kind`: `slide` or `transcript`;
- `citation`: `slides p.3` or `lecture 04:12-04:31`;
- `score`, `title`, `snippet`;
- `start` / `end` seconds for transcript units (`null` for slides) so a player can seek;
- `matched_terms`: query terms that literally occur in the unit, for explainability.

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
scholarvoice transcribe lecture.wav [--out t.json] [--model tiny] [--language en]
scholarvoice ingest --pdf deck.pdf [--audio lecture.wav | --transcript t.json] --out index.json
scholarvoice ask index.json "question" [--top 5] [--explain] [--json]
scholarvoice notes index.json [--out notes.md]
scholarvoice cards index.json [--limit 20] [--json | --csv]
scholarvoice demo
```

Exit codes: `0` success, `2` invalid input. `ingest` requires at least one source and
rejects audio plus transcript in the same call. CSV cards use the column order
`front,back,kind,citation` for direct Anki import.

## Non-goals

- No cloud APIs, no telemetry.
- No OCR for scanned slides.
- No LLM-generated prose; notes are extraction plus alignment.
- No speaker diarization.
- No compressed audio decoding in v0.1; PCM WAV only.
- No language-specific stemming; BM25 uses the same tokenizer for English and Arabic
  text, which is a documented limitation rather than a claim of multilingual quality.
- No incremental index: a new recording means a new ingest.
