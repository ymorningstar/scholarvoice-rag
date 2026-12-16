# scholarvoice-rag

**Your lecture is two artifacts — a recording and a slide deck. This turns them into one searchable, citable study index, and never uploads either.**

[![License: MIT](https://img.shields.io/badge/License-MIT-success.svg)](LICENSE)
[![CI](https://github.com/ymorningstar/scholarvoice-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/ymorningstar/scholarvoice-rag/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-success.svg)
![Offline](https://img.shields.io/badge/Offline-local--first-success.svg)
![Whisper](https://img.shields.io/badge/Whisper-faster--whisper-success.svg)
![PyMuPDF](https://img.shields.io/badge/PDF-PyMuPDF-success.svg)

![Live Demo](docs/demo.gif)

*Recorded from a real run: BM25 retrieval with lecture timestamps and slide pages.*

`scholarvoice-rag` transcribes a lecture with **faster-whisper** on your machine, extracts
slides with **PyMuPDF**, aligns each slide to the transcript windows that explain it, and
answers questions with real citations: `lecture 00:34-00:39` or `slides p.3`. It also
renders Markdown notes and flashcard rows you can import into Anki.

No API keys, no cloud transcription, no LLM summaries pretending to be notes. Retrieval
is BM25; cards are extracted with explicit rules; every claim in a note points at a
timestamp or a page.

---

## The gap between hearing and reading

A 45-minute lecture contains maybe 3,000 words of explanation that exist nowhere in the
slides. The slides contain structure and terminology that the speaker only gestures at.
Students usually resolve this by re-listening to the whole recording before an exam,
which is the least efficient possible index.

Three concrete failures this tool targets:

1. **"Where did the lecturer explain this slide?"** The slide says *statistics can be
   stale*; the explanation is at minute 34, not in the PDF.
2. **"Find the part about join order."** Keyword search over a transcript you do not
   have yet is impossible, and cloud transcriptions send private audio off-device.
3. **"Make flashcards from this lecture."** Manually re-reading 43 minutes to write 20
   cards is the task nobody does.

The output is a JSON index, a Markdown note set, and a CSV of cards — all derived from
local audio and a local PDF.

## Pipeline

```mermaid
flowchart LR
    A[lecture.wav<br/>PCM 8/16/32-bit] --> B[load_wav<br/>16 kHz mono float32]
    B --> C[faster-whisper<br/>CTranslate2]
    C --> D[transcript.json<br/>timestamps + text]
    E[deck.pdf] --> F[PyMuPDF<br/>page text]
    F --> G[slides<br/>title + bullets]
    D --> H[BM25 alignment<br/>title-weighted]
    G --> H
    H --> I[index.json<br/>notes · evidence · cards]
    I --> J[ask · notes · cards<br/>citations always attached]
```

Annotated source layout:

```text
src/scholarvoice/
├── audio.py       # PCM WAV -> 16 kHz mono float32 (no PyAV dependency)
├── whisper.py     # faster-whisper wrapper with an injectable model factory
├── transcript.py  # segment model, validation, JSON round-trip, mm:ss
├── slides.py      # PyMuPDF page extraction, titles, bullet cleanup
├── retrieval.py   # BM25 (k1=1.5, b=0.75) + matched-term tracing
├── ingest.py      # alignment, index build, save/load validation
├── ask.py         # cited retrieval with seek offsets
├── cards.py       # definition + slide flashcards
├── notes.py       # Markdown study notes
└── cli.py         # transcribe, ingest, ask, notes, cards, demo
tests/             # 119 tests (one opt-in real-Whisper integration test)
examples/          # 3-page deck, 43.5 s WAV, real Whisper transcript
benchmarks/        # measured WER, latency, PDF and BM25 scaling
```

## Install

Python 3.10+. `faster-whisper` pulls CTranslate2 wheels; PyMuPDF ships its own binaries.

**Windows (PowerShell)**

```powershell
git clone https://github.com/ymorningstar/scholarvoice-rag.git
cd scholarvoice-rag
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
scholarvoice --version
```

**macOS / Linux**

```bash
git clone https://github.com/ymorningstar/scholarvoice-rag.git
cd scholarvoice-rag
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
scholarvoice --version
```

Not on PyPI yet; install from the clone. The first transcription downloads and caches
the `tiny` model (about 75 MB) under your user cache directory. It is downloaded once,
then every run is offline.

### Windows executable

Tagged builds publish `scholarvoice-<version>-windows-x64.exe` under
[Releases](https://github.com/ymorningstar/scholarvoice-rag/releases/latest). It is a
PyInstaller one-file CLI with Python, CTranslate2, PyMuPDF, and the faster-whisper runtime
embedded; it is not an installer, and it is unsigned, so SmartScreen may warn once. Model
weights are not bundled: the first `transcribe` downloads `tiny` exactly as the pip install
does. Ingest, ask, notes, and cards stay offline. Verify the download first:

```powershell
certutil -hashfile .\scholarvoice-0.2.1-windows-x64.exe SHA256
.\scholarvoice-0.2.1-windows-x64.exe --version
.\scholarvoice-0.2.1-windows-x64.exe demo
```

The exe is roughly 170 MB on disk because the ML runtime is inside it and unpacks to a
temporary directory on each start.

### Bring your own model keys (BYOK)

`scholarvoice llm` adds a self-contained answering layer for your own notes: **85 providers** (free, cloud, local, custom base URL), AES-256-GCM encrypted keys, live model discovery with curated fallback, ordered `provider:model` chains, a circuit breaker, jittered 429/5xx backoff, and a usage ledger.

```powershell
scholarvoice llm providers --kind free
$env:GROQ_API_KEY | scholarvoice llm vault set groq
scholarvoice notes index.json --out notes.md
scholarvoice llm ask "Explain query planning in two sentences" --file notes.md --chain "groq:llama-3.3-70b-versatile,ollama:llama3.2"
```

`--offline` returns an explicit `[offline deterministic]` extract, so the offline-first claim stays honest when no key is configured. Keys live in `~/.scholarvoice/llm-vault.json` encrypted with AES-256-GCM; the master key comes from `LLM_VAULT_KEY` or a `0600` key file. The ledger records provider, model, status, and latency only. SDK-signed providers (Bedrock, Vertex service accounts) fail clearly instead of faking a response.

## A walkthrough with real output

The repository ships a synthesized 43.5-second lecture (`examples/lecture.wav`) and the
three-page deck it accompanies (`examples/deck.pdf`). Everything below is the actual
output of the commands shown.

### 1. Transcribe

```text
$ scholarvoice transcribe examples/lecture.wav --model tiny
[00:00-00:03] Today we will look at database indexes.
[00:03-00:07] An index is an auxiliary data structure that speeds up lookups
[00:07-00:10] at the cost of extra rights and disk space.
[00:10-00:15] Think of the index as a sorted map that the engine can search quickly.
... (7 more timestamped lines omitted)
```

The three recognition errors in the full transcript — `rights` for `writes`, `AB plus`
for `B plus`, `logarithmicly` for `logarithmically` — are real model output, not a
cleanup pass. Measured WER against the known script is **3.67%** (see benchmarks).

### 2. Ingest slides and speech together

```text
$ scholarvoice ingest --pdf examples/deck.pdf --audio examples/lecture.wav --model tiny --out index.json
indexed 3 slides, 11 segments, 3 notes (3 aligned), 4 cards -> index.json
```

If you already have a transcript (or want to skip model download), pass
`--transcript examples/lecture-transcript.json`. The checked-in transcript is the real
Whisper output above.

### 3. Ask a question, see the evidence

```text
$ scholarvoice ask index.json "Why can a query plan become slow?" --top 2 --explain
1. [lecture 00:34-00:39] score 5.140 (transcript)
   If statistics are stale, the estimate is wrong and the plan can be slow.
   matched: can, plan, slow
2. [slides p.3] score 3.330 (slide)
   Query Planning - The planner estimates cardinality before choosing a join order - Statistics can be stale after large data changes - EXPLAIN shows the plan the engine actually executed
   matched: can, query, plan
```

The `--json` form adds `start` and `end` seconds for audio results, so a front-end can
seek the player directly, and `matched_terms` so the ranking is inspectable.

### 4. Render notes

```text
$ scholarvoice notes index.json --out notes.md
notes written to notes.md
```

The Markdown pairs each slide's own bullets with the transcript window that explains
it, then appends a glossary extracted from definitions in the recording.

### 5. Export flashcards

```text
$ scholarvoice cards index.json --limit 2 --csv
front,back,kind,citation
"What does ""index"" mean?",An index is an auxiliary data structure that speeds up lookups,definition,lecture 00:03-00:07
"What are the key points of ""Database Indexes""?",An index is an auxiliary data structure that speeds up lookups; Indexes trade write cost and disk space for read speed; The planner chooses an index when selectivity is high,slide,slides p.1
```

The header order (`front,back,kind,citation`) is deliberate: Anki's CSV importer maps
the first two columns to the card faces and ignores the rest.

## Command reference

| Command | Purpose | Flags |
| --- | --- | --- |
| `transcribe AUDIO` | run faster-whisper on a PCM WAV | `--out`, `--model`, `--language`, `--json` |
| `ingest` | build the index from PDF + audio or transcript | `--pdf`, `--audio`, `--transcript`, `--out`, `--model`, `--language`, `--json` |
| `ask INDEX QUERY` | cited BM25 retrieval | `--top` (1–25), `--explain`, `--json` |
| `notes INDEX` | Markdown notes | `--out` |
| `cards INDEX` | flashcards | `--limit` (1–200), `--json`, `--csv` |
| `demo` | run the embedded three-slide fixture | `--json` |

Exit codes: `0` success, `2` invalid input (missing sources, unreadable PDF/WAV, bad
budget, malformed index).

**Index shape**

```json
{
  "version": 1,
  "metadata": {"pdf": "deck.pdf", "audio": "lecture.wav", "model": "tiny", "language": "en"},
  "duration": 43.467,
  "slides": [{"page": 1, "title": "Database Indexes", "text": "..."}],
  "segments": [{"start": 0.0, "end": 3.0, "text": "..."}],
  "notes": [{"page": 1, "title": "...", "evidence": [{"start": 0, "end": 10, "text": "...", "score": 14.25, "citation": "lecture 00:00-00:10"}]}],
  "cards": [{"kind": "definition", "front": "...", "back": "...", "citation": "..."}]
}
```

## How alignment actually works

For every slide, the text `title + title + bullets` becomes a BM25 query against all
transcript segments. Repeating the title is intentional: a title like *B+Tree Lookups*
is a stronger signal than any single generic bullet, and a student expects the B+tree
explanation, not the segment that happens to share the word "page".

The three highest-scoring segments with positive scores are kept, adjacent segments are
merged into one window, and the window records the **mean** score. A slide with no
positive match keeps an empty evidence list, and the CLI counts it in
`(N aligned)` so silence about a slide is visible rather than hidden.

Retrieval (`ask`) is plain BM25 over pages and segments with `k1=1.5`, `b=0.75`, Unicode
word tokens of length ≥ 2, and deterministic tie-breaking by source order. There is no
embedding model, so "why did this rank?" has a literal answer: `matched_terms`.

## What was measured

Real numbers from `benchmarks/benchmark.py` on Windows 11, Python 3.14.10, tiny Whisper
model on CPU at int8:

| audio s | model load s | transcribe s | real-time factor | WER |
|---:|---:|---:|---:|---:|
| 43.47 | 3.47 | 2.82 | 0.065 | 3.67% |

| segments | build_index s | ask s | peak MiB |
|---:|---:|---:|---:|
| 1,000 | 0.005 | 0.0195 | 0.89 |
| 10,000 | 0.040 | 0.1992 | 8.96 |
| 100,000 | 0.561 | 2.165 | 89.70 |

The full method, the exact transcript, and the caveats (TTS rather than a human voice,
linear query cost due to re-tokenisation, tiny text-only PDF pages) are in
[`benchmarks/RESULTS.md`](benchmarks/RESULTS.md).

## Practical recipes

### Revise one slide in ninety seconds

```powershell
scholarvoice ask index.json "What did the lecturer say about stale statistics?" --explain
```

You get the slide page for structure and the exact minute range for the explanation.
Open the recording at `start`, not at minute zero.

### Build an Anki deck from every lecture in a folder

```powershell
Get-ChildItem .\lectures\*.wav | ForEach-Object {
    $stem = $_.BaseName
    scholarvoice ingest --pdf ".\lectures\$stem.pdf" --audio $_.FullName --model tiny --out "$stem.index.json"
    scholarvoice cards "$stem.index.json" --limit 200 --csv | Out-File -Encoding utf8 "$stem.cards.csv"
}
```

The CSV files import directly into Anki; `kind` and `citation` come along for filtering.

### Check whether your slides and recording drifted apart

```text
$ scholarvoice ingest --pdf deck.pdf --transcript lecture.json --out index.json
indexed 12 slides, 340 segments, 12 notes (9 aligned), 54 cards -> index.json
```

If `aligned` is far below the slide count, those slides were never discussed or used
vocabulary the transcript never mentions. That is a useful signal before you trust a
deck as exam material.

### Feed a study bot without giving it the audio

Expose `index.json` and the `ask`/`notes` outputs. The index already contains the
text needed to answer with citations; the raw WAV never needs to leave the machine.

## Deliberate limits

- **PCM WAV only for transcription.** The decoder is our own `wave`-based loader
  (8-, 16-, or 32-bit PCM, any sample rate, mono or stereo). MP3/M4A are rejected with a
  clear error instead of silently failing through a broken PyAV path. Convert first if
  your recorder produces compressed audio.
- **No OCR.** Scanned slide images extract as empty pages and are shown as
  `Page N` with no bullets. The tool refuses to pretend it read them.
- **No LLM prose.** Notes are extraction plus alignment. Definition cards come from
  sentence patterns and can be wrong when speech recognition is wrong; the citation is
  there so you can check.
- **No stemming.** The same tokenizer handles English and Arabic, so Arabic morphology
  is not normalized. BM25 over Arabic text works at the surface-form level only.
- **Linear query cost.** Every `ask` tokenizes the whole corpus; at 100k segments that is
  about 2.2 s. An inverted-index query path is the obvious optimisation and is not
  claimed here.
- **Top-3 alignment.** A slide discussed in five separate places keeps only the three
  best windows. The setting is a constant in `ingest.py`, not a promise of exhaustive
  coverage.

## FAQ

**Does it work without an internet connection?** Yes after the one-time model download.
Nothing in ingestion, alignment, retrieval, notes, or cards calls the network.

**Why not Whisper via PyAV?** The installed `faster-whisper`/`av` pair disagreed about a
decoder keyword in this environment. Decoding PCM WAV with the standard library removed
that failure mode and made the audio path unit-testable. Compressed formats are the
documented trade-off.

**Can I use a bigger model?** `--model small`, `medium`, or `large-v3` are passed straight
to `faster-whisper`. Expect proportionally slower CPU transcription; the benchmark used
`tiny`, so no larger-model number is claimed.

**Does it handle Arabic lectures?** Whisper detects and transcribes Arabic; storage is
UTF-8. Retrieval tokenizes Arabic words but does not stem them, so matching is exact-form.
The included fixture is English; no Arabic accuracy number is claimed.

**Where are cards generated from?** Two rules: sentences matching
`<term> is|are|means|refers to <answer>` become definition cards; each slide with bullets
becomes a key-points card. Deduplicated by question text, capped at 200.

## License

MIT © Youssif Abdelfattah. See [LICENSE](LICENSE).
