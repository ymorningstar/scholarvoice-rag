# Measured results

All numbers below come from `benchmarks/benchmark.py` on the machine described. The
Whisper section ran the real `tiny` model over the fixture WAV; nothing is simulated.

## Environment

| Component | Version |
| --- | --- |
| OS | Windows 11 Pro (10.0.26300) |
| CPU | local laptop, no CUDA used |
| Python | 3.14.10 |
| faster-whisper | 1.2.1 |
| CTranslate2 | 4.9.3 |
| PyMuPDF | 2.2.0 |
| Whisper model | `tiny`, `int8`, CPU |

## Real speech recognition

The fixture is a 43.47-second synthesized lecture (Windows SAPI) whose script is known
verbatim, so word error rate can be measured against ground truth rather than guessed.

| audio s | model load s | transcribe s | real-time factor | segments | WER |
|---:|---:|---:|---:|---:|---:|
| 43.47 | 3.47 | 2.82 | 0.065 | 11 | 3.67% |

- **Real-time factor 0.065** means 1 second of CPU work transcribes ~15 seconds of audio.
- **WER 3.67%** is computed with a Levenshtein alignment over normalized words against
  the script that was synthesized. The three substitutions in the output are
  `writes -> rights`, `B plus -> AB plus`, and `logarithmically -> logarithmicly`.
- Transcript produced by the run:

```text
Today we will look at database indexes. An index is an auxiliary data structure that speeds up lookups at the cost of extra rights and disk space. Think of the index as a sorted map that the engine can search quickly. Most relational engines use AB plus tree. Internal nodes route the search and leaves hold the entries, so a lookup grows logarithmicly with the number of keys. Query planning happens before execution. The planner estimates cardinality from statistics, then chooses a join order. If statistics are stale, the estimate is wrong and the plan can be slow. Use explain to see the plan the engine actually executed.
```

Caveats: the audio is TTS, not a human lecture with room noise, accents, or crosstalk.
WER against a single clean speaker overstates accuracy compared with a real classroom
recording. The model download happens once and is cached outside the repository.

## PDF extraction

Each page has a title plus five short bullet lines, generated with PyMuPDF itself.

| PDF pages | slides | extract s |
|---:|---:|---:|
| 50 | 50 | 0.0589 |
| 200 | 200 | 0.0608 |

Extraction cost barely moved because the pages are tiny and text-based. A 200-page
scanned deck would need OCR, which this project deliberately does not ship.

## BM25 retrieval and index building

Synthetic transcript segments with an 8-word vocabulary drawn from 20 domain terms;
each query asks for the top 5. Times are medians of three `ask` calls.

| segments | build_index s | ask s | peak MiB | results |
|---:|---:|---:|---:|---:|
| 1,000 | 0.005 | 0.0195 | 0.89 | 5 |
| 10,000 | 0.040 | 0.1992 | 8.96 | 5 |
| 100,000 | 0.561 | 2.165 | 89.70 | 5 |

- `ask` is linear in corpus size: 100× more segments costs ~111× the query time,
  because every query re-tokenizes every unit. This is the simple, deterministic
  design; an inverted-index query path is the obvious next optimisation.
- Memory grows with the index because each unit's token list, term frequencies, and
  document frequencies are kept in Python dictionaries.
- `build_index` here had zero slides, so it measured transcript normalization and card
  extraction only; alignment cost is `slides × segments` BM25 scoring and was measured
  separately at fixture scale (3 × 11) in the test suite.

## Reproduction

```bash
python -m pip install -e ".[dev]"
python benchmarks/benchmark.py
```

The Whisper section needs `examples/lecture.wav` and a cached `tiny` model. If the model
cannot be loaded, the benchmark prints a `skipped` object instead of failing.
