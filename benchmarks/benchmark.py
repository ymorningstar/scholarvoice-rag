"""Measured benchmark: real Whisper accuracy/latency, PDF extraction, BM25 scaling.

Run: python benchmarks/benchmark.py
The Whisper section needs the tiny model (download once, then cached) and the
fixture WAV. If it is unavailable the section is reported as skipped.
"""

from __future__ import annotations

import json
import platform
import statistics
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pymupdf

from scholarvoice import __version__
from scholarvoice.ask import ask
from scholarvoice.ingest import build_index
from scholarvoice.transcript import Segment, Transcript

REFERENCE = (
    "Today we will look at database indexes. An index is an auxiliary data structure "
    "that speeds up lookups, at the cost of extra writes and disk space. Think of the "
    "index as a sorted map that the engine can search quickly. Most relational engines "
    "use a B plus tree. Internal nodes route the search and leaves hold the entries, so "
    "a lookup grows logarithmically with the number of keys. Query planning happens "
    "before execution. The planner estimates cardinality from statistics, then chooses "
    "a join order. If statistics are stale, the estimate is wrong and the plan can be "
    "slow. Use explain to see the plan the engine actually executed."
)
SIZES = (1_000, 10_000, 100_000)
WORDS = [
    "index", "lookup", "planner", "statistics", "cardinality", "join", "order",
    "tree", "leaf", "page", "cache", "query", "slow", "estimate", "stale",
    "explain", "execution", "storage", "selectivity", "buffer",
]


def _normalise(text: str) -> list[str]:
    cleaned = "".join(character.lower() if character.isalnum() else " " for character in text)
    return cleaned.split()


def word_error_rate(reference: str, hypothesis: str) -> float:
    ref = _normalise(reference)
    hyp = _normalise(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    previous = list(range(len(hyp) + 1))
    for row, ref_word in enumerate(ref, start=1):
        current = [row]
        for column, hyp_word in enumerate(hyp, start=1):
            cost = 0 if ref_word == hyp_word else 1
            current.append(min(
                previous[column] + 1,
                current[column - 1] + 1,
                previous[column - 1] + cost,
            ))
        previous = current
    return previous[-1] / len(ref)


def whisper_section() -> dict:
    audio = ROOT / "examples" / "lecture.wav"
    try:
        from scholarvoice.whisper import Transcriber

        load_start = time.perf_counter()
        transcriber = Transcriber()
        transcriber._get_model()
        load_seconds = time.perf_counter() - load_start
        start = time.perf_counter()
        transcript = transcriber.transcribe(audio, language="en")
        transcribe_seconds = time.perf_counter() - start
    except Exception as exc:  # noqa: BLE001 - benchmark should degrade, not crash
        return {"skipped": f"{type(exc).__name__}: {exc}"}
    spoken = " ".join(segment.text for segment in transcript.segments)
    return {
        "model": "tiny",
        "device": "cpu/int8",
        "audio_seconds": round(transcript.duration, 2),
        "load_seconds": round(load_seconds, 2),
        "transcribe_seconds": round(transcribe_seconds, 2),
        "real_time_factor": round(transcribe_seconds / transcript.duration, 3),
        "segments": len(transcript.segments),
        "wer": round(word_error_rate(REFERENCE, spoken), 4),
        "transcript": spoken,
    }


def pdf_section() -> list[dict]:
    rows = []
    for pages in (50, 200):
        document = pymupdf.open()
        for index in range(pages):
            page = document.new_page()
            page.insert_text((72, 72), f"Slide {index + 1}", fontsize=18)
            for line in range(5):
                page.insert_text((72, 110 + line * 20), f"- point {index}-{line}", fontsize=12)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "deck.pdf"
            document.save(path)
            document.close()
            from scholarvoice.slides import extract_slides

            start = time.perf_counter()
            slides = extract_slides(path)
            elapsed = time.perf_counter() - start
        rows.append({"pages": pages, "slides": len(slides), "seconds": round(elapsed, 4)})
    return rows


def synthetic_transcript(count: int) -> Transcript:
    segments = []
    for index in range(count):
        words = [WORDS[(index * 7 + offset) % len(WORDS)] for offset in range(8)]
        segments.append(Segment(index, index + 2, " ".join(words)))
    return Transcript(language="en", duration=count * 2, segments=segments)


def bm25_section() -> list[dict]:
    rows = []
    for size in SIZES:
        transcript = synthetic_transcript(size)
        build_start = time.perf_counter()
        index = build_index([], transcript, {})
        build_seconds = time.perf_counter() - build_start

        times = []
        for _ in range(3):
            start = time.perf_counter()
            results = ask(index, "planner statistics stale join", 5)
            times.append(time.perf_counter() - start)
        tracemalloc.start()
        ask(index, "planner statistics stale join", 5)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        rows.append({
            "segments": size,
            "build_index_seconds": round(build_seconds, 3),
            "ask_seconds": round(statistics.median(times), 4),
            "peak_mib": round(peak / (1024 * 1024), 2),
            "results": len(results),
        })
    return rows


def main() -> None:
    if "--no-whisper" in sys.argv[1:]:
        whisper: dict = {"skipped": "--no-whisper"}
    else:
        whisper = whisper_section()
    report = {
        "tool": "scholarvoice-rag",
        "version": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "whisper": whisper,
        "pdf": pdf_section(),
        "bm25": bm25_section(),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print()
    whisper = report["whisper"]
    if "skipped" not in whisper:
        print(
            f"Whisper tiny: {whisper['audio_seconds']}s audio -> "
            f"{whisper['transcribe_seconds']}s (RTF {whisper['real_time_factor']}), "
            f"WER {whisper['wer'] * 100:.1f}%, {whisper['segments']} segments"
        )
    else:
        print("Whisper skipped:", whisper["skipped"])
    print()
    print("| PDF pages | slides | extract s |")
    print("|---:|---:|---:|")
    for row in report["pdf"]:
        print(f"| {row['pages']} | {row['slides']} | {row['seconds']:.4f} |")
    print()
    print("| segments | build_index s | ask s | peak MiB | results |")
    print("|---:|---:|---:|---:|---:|")
    for row in report["bm25"]:
        print(
            f"| {row['segments']} | {row['build_index_seconds']:.3f} | "
            f"{row['ask_seconds']:.4f} | {row['peak_mib']:.2f} | {row['results']} |"
        )


if __name__ == "__main__":
    main()
