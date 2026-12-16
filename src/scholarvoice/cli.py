"""scholarvoice command line: transcribe, ingest, ask, notes, cards, demo."""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from pathlib import Path

from scholarvoice import __version__
from scholarvoice.ask import ask
from scholarvoice.ingest import build_index, load_index, save_index
from scholarvoice.llm_gateway import register_cli as register_llm_cli
from scholarvoice.notes import render_notes
from scholarvoice.slides import Slide, extract_slides
from scholarvoice.transcript import (
    Segment,
    Transcript,
    format_timestamp,
    load_transcript,
    save_transcript,
)
from scholarvoice.whisper import DEFAULT_MODEL, Transcriber


def _fail(message: str) -> int:
    print(f"error: {message}", file=sys.stderr)
    return 2


def _cmd_transcribe(args: argparse.Namespace) -> int:
    try:
        transcript = Transcriber(model_size=args.model).transcribe(args.audio, args.language)
        if args.out:
            save_transcript(transcript, args.out)
    except (OSError, ValueError, RuntimeError) as exc:
        return _fail(str(exc))
    if args.out:
        print(f"transcribed {len(transcript.segments)} segments ({transcript.language}) -> {args.out}")
    elif args.json:
        print(json.dumps(transcript.to_dict(), indent=2, ensure_ascii=False))
    else:
        for segment in transcript.segments:
            print(f"[{format_timestamp(segment.start)}-{format_timestamp(segment.end)}] {segment.text}")
    return 0


def _cmd_ingest(args: argparse.Namespace) -> int:
    if not args.pdf and not args.audio and not args.transcript:
        return _fail("provide --pdf, --audio, or --transcript")
    if args.audio and args.transcript:
        return _fail("use --audio or --transcript, not both")
    try:
        slides = extract_slides(args.pdf) if args.pdf else []
        transcript: Transcript | None = None
        model_used: str | None = None
        if args.transcript:
            transcript = load_transcript(args.transcript)
        elif args.audio:
            transcript = Transcriber(model_size=args.model).transcribe(args.audio, args.language)
            model_used = args.model
        index = build_index(slides, transcript, {
            "pdf": args.pdf,
            "audio": args.audio,
            "transcript": args.transcript,
            "model": model_used,
            "language": transcript.language if transcript else None,
        })
        save_index(index, args.out)
    except (OSError, ValueError, RuntimeError) as exc:
        return _fail(str(exc))

    aligned = sum(1 for note in index["notes"] if note["evidence"])
    summary = {
        "out": args.out,
        "slides": len(index["slides"]),
        "segments": len(index["segments"]),
        "notes": len(index["notes"]),
        "aligned_slides": aligned,
        "cards": len(index["cards"]),
        "language": index["metadata"].get("language"),
    }
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"indexed {summary['slides']} slides, {summary['segments']} segments, "
            f"{summary['notes']} notes ({aligned} aligned), {summary['cards']} cards -> {args.out}"
        )
    return 0


def _cmd_ask(args: argparse.Namespace) -> int:
    try:
        index = load_index(args.index)
        results = ask(index, args.query, args.top)
    except (OSError, ValueError) as exc:
        return _fail(str(exc))
    if args.json:
        print(json.dumps({"query": args.query, "results": results}, indent=2, ensure_ascii=False))
    else:
        if not results:
            print("(no matching passages)")
        for number, result in enumerate(results, start=1):
            print(f"{number}. [{result['citation']}] score {result['score']:.3f} ({result['kind']})")
            print(f"   {result['snippet']}")
            if args.explain:
                print(f"   matched: {', '.join(result['matched_terms']) or '-'}")
    return 0


def _cards_csv(cards: list[dict]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["front", "back", "kind", "citation"])
    for card in cards:
        writer.writerow([card["front"], card["back"], card["kind"], card["citation"]])
    return buffer.getvalue()


def _cmd_notes(args: argparse.Namespace) -> int:
    try:
        index = load_index(args.index)
    except (OSError, ValueError) as exc:
        return _fail(str(exc))
    markdown = render_notes(index)
    if args.out:
        Path(args.out).write_text(markdown, encoding="utf-8")
        print(f"notes written to {args.out}")
    else:
        print(markdown, end="")
    return 0


def _cmd_cards(args: argparse.Namespace) -> int:
    if isinstance(args.limit, bool) or not 1 <= args.limit <= 200:
        return _fail("--limit must be between 1 and 200")
    try:
        index = load_index(args.index)
    except (OSError, ValueError) as exc:
        return _fail(str(exc))
    cards = index["cards"][: args.limit]
    if args.csv:
        print(_cards_csv(cards), end="")
    elif args.json:
        print(json.dumps({"cards": cards, "total": len(index["cards"])}, indent=2, ensure_ascii=False))
    elif not cards:
        print("(no cards)")
    else:
        for card in cards:
            print(f"[{card['kind']}] {card['front']}  ({card['citation']})")
            print(f"   {card['back']}")
    return 0


DEMO_SLIDES = [
    Slide(
        page=1,
        title="Database Indexes",
        text=(
            "Database Indexes\n"
            "- An index is an auxiliary data structure that speeds up lookups\n"
            "- Indexes trade write cost and disk space for read speed\n"
            "- The planner chooses an index when selectivity is high"
        ),
    ),
    Slide(
        page=2,
        title="B+Tree Lookups",
        text=(
            "B+Tree Lookups\n"
            "- A B+tree keeps keys sorted inside fixed-size pages\n"
            "- Internal nodes route searches; leaves hold the entries\n"
            "- Lookup cost grows logarithmically with the number of keys"
        ),
    ),
    Slide(
        page=3,
        title="Query Planning",
        text=(
            "Query Planning\n"
            "- The planner estimates cardinality before choosing a join order\n"
            "- Statistics can be stale after large data changes\n"
            "- EXPLAIN shows the plan the engine actually executed"
        ),
    ),
]

DEMO_TRANSCRIPT = Transcript(
    language="en",
    duration=43.47,
    segments=[
        Segment(0.0, 3.0, "Today we will look at database indexes."),
        Segment(3.0, 7.0, "An index is an auxiliary data structure that speeds up lookups"),
        Segment(7.0, 10.0, "at the cost of extra rights and disk space."),
        Segment(10.0, 14.0, "Think of the index as a sorted map that the engine can search quickly."),
        Segment(14.0, 18.0, "Most relational engines use AB plus tree."),
        Segment(18.0, 21.0, "Internal nodes route the search and leaves hold the entries,"),
        Segment(21.0, 25.0, "so a lookup grows logarithmicly with the number of keys."),
        Segment(25.0, 28.0, "Query planning happens before execution."),
        Segment(29.0, 34.0, "The planner estimates cardinality from statistics, then chooses a join order."),
        Segment(34.0, 39.0, "If statistics are stale, the estimate is wrong and the plan can be slow."),
        Segment(39.0, 43.0, "Use explain to see the plan the engine actually executed."),
    ],
)


def _cmd_demo(args: argparse.Namespace) -> int:
    index = build_index(DEMO_SLIDES, DEMO_TRANSCRIPT, {"pdf": "built-in", "transcript": "built-in"})
    results = ask(index, "Why can a query plan become slow?", 3)
    if args.json:
        print(json.dumps({
            "slides": len(index["slides"]),
            "segments": len(index["segments"]),
            "notes": len(index["notes"]),
            "cards": len(index["cards"]),
            "results": results,
        }, indent=2, ensure_ascii=False))
        return 0
    aligned = sum(1 for note in index["notes"] if note["evidence"])
    print(
        f"demo index: {len(index['slides'])} slides, {len(index['segments'])} segments, "
        f"{len(index['notes'])} notes ({aligned} aligned), {len(index['cards'])} cards"
    )
    print("Ask: Why can a query plan become slow?")
    for number, result in enumerate(results, start=1):
        print(f"{number}. [{result['citation']}] score {result['score']:.3f}")
        print(f"   {result['snippet']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scholarvoice",
        description="Offline lecture study workbench: Whisper, PyMuPDF, and BM25 citations.",
    )
    parser.add_argument("--version", action="version", version=f"scholarvoice {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    transcribe = sub.add_parser("transcribe", help="run faster-whisper over a PCM WAV")
    transcribe.add_argument("audio")
    transcribe.add_argument("--out", default=None)
    transcribe.add_argument("--model", default=DEFAULT_MODEL)
    transcribe.add_argument("--language", default=None)
    transcribe.add_argument("--json", action="store_true")
    transcribe.set_defaults(func=_cmd_transcribe)

    ingest = sub.add_parser("ingest", help="build a study index from slides and audio")
    ingest.add_argument("--pdf", default=None)
    ingest.add_argument("--audio", default=None)
    ingest.add_argument("--transcript", default=None)
    ingest.add_argument("--out", default="index.json")
    ingest.add_argument("--model", default=DEFAULT_MODEL)
    ingest.add_argument("--language", default=None)
    ingest.add_argument("--json", action="store_true")
    ingest.set_defaults(func=_cmd_ingest)

    ask_cmd = sub.add_parser("ask", help="retrieve cited passages from an index")
    ask_cmd.add_argument("index")
    ask_cmd.add_argument("query")
    ask_cmd.add_argument("--top", type=int, default=5)
    ask_cmd.add_argument("--explain", action="store_true", help="print the query terms each passage matched")
    ask_cmd.add_argument("--json", action="store_true")
    ask_cmd.set_defaults(func=_cmd_ask)

    notes = sub.add_parser("notes", help="render aligned Markdown notes")
    notes.add_argument("index")
    notes.add_argument("--out", default=None)
    notes.set_defaults(func=_cmd_notes)

    cards = sub.add_parser("cards", help="print generated flashcards")
    cards.add_argument("index")
    cards.add_argument("--limit", type=int, default=20)
    cards.add_argument("--json", action="store_true")
    cards.add_argument("--csv", action="store_true", help="emit front,back,kind,citation for Anki imports")
    cards.set_defaults(func=_cmd_cards)

    demo = sub.add_parser("demo", help="run the embedded database-indexes lecture")
    demo.add_argument("--json", action="store_true")
    demo.set_defaults(func=_cmd_demo)

    register_llm_cli(sub)
    return parser


def entrypoint(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


def main() -> None:
    raise SystemExit(entrypoint())


if __name__ == "__main__":
    main()
