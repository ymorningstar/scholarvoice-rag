import json

import pytest

from scholarvoice import __version__
from scholarvoice.cli import entrypoint


def test_version_flag(capsys):
    with pytest.raises(SystemExit) as excinfo:
        entrypoint(["--version"])
    assert excinfo.value.code == 0
    assert capsys.readouterr().out.strip() == f"scholarvoice {__version__}"


def test_demo_human_output(capsys):
    assert entrypoint(["demo"]) == 0
    output = capsys.readouterr().out
    assert output.startswith("demo index: 3 slides, 11 segments, 3 notes (3 aligned), 4 cards")
    assert "Ask: Why can a query plan become slow?" in output
    assert "[lecture 00:34-00:39]" in output


def test_demo_json_output(capsys):
    assert entrypoint(["demo", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["slides"] == 3
    assert payload["cards"] == 4
    assert payload["results"][0]["citation"] == "lecture 00:34-00:39"


def test_ingest_and_query_pipeline(deck_path, transcript_path, tmp_path, capsys):
    out = tmp_path / "index.json"
    assert entrypoint([
        "ingest", "--pdf", str(deck_path), "--transcript", str(transcript_path),
        "--out", str(out), "--json",
    ]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary == {
        "out": str(out),
        "slides": 3,
        "segments": 11,
        "notes": 3,
        "aligned_slides": 3,
        "cards": 4,
        "language": "en",
    }
    assert out.is_file()

    assert entrypoint(["ask", str(out), "query plan slow", "--top", "2", "--json"]) == 0
    answer = json.loads(capsys.readouterr().out)
    assert answer["query"] == "query plan slow"
    assert len(answer["results"]) == 2
    assert answer["results"][0]["citation"].startswith("lecture ")

    assert entrypoint(["cards", str(out), "--limit", "2", "--json"]) == 0
    cards = json.loads(capsys.readouterr().out)
    assert len(cards["cards"]) == 2
    assert cards["total"] == 4

    notes_path = tmp_path / "notes.md"
    assert entrypoint(["notes", str(out), "--out", str(notes_path)]) == 0
    assert "notes written to" in capsys.readouterr().out
    markdown = notes_path.read_text(encoding="utf-8")
    assert "## Slide 2: B+Tree Lookups" in markdown


def test_ask_explain_prints_matched_terms(study_index, tmp_path, capsys):
    out = tmp_path / "index.json"
    out.write_text(json.dumps(study_index), encoding="utf-8")
    assert entrypoint(["ask", str(out), "query plan slow", "--top", "1", "--explain"]) == 0
    output = capsys.readouterr().out
    assert "matched: " in output
    assert "plan" in output


def test_cards_csv_export(study_index, tmp_path, capsys):
    out = tmp_path / "index.json"
    out.write_text(json.dumps(study_index), encoding="utf-8")
    assert entrypoint(["cards", str(out), "--csv", "--limit", "2"]) == 0
    output = capsys.readouterr().out
    assert output.splitlines()[0] == "front,back,kind,citation"
    assert 'What does ""index"" mean?' in output
    assert "\r" not in output and "\n\n" not in output


def test_ingest_pdf_only(deck_path, tmp_path, capsys):
    out = tmp_path / "slides-only.json"
    assert entrypoint(["ingest", "--pdf", str(deck_path), "--out", str(out)]) == 0
    assert "0 segments" in capsys.readouterr().out
    index = json.loads(out.read_text(encoding="utf-8"))
    assert all(card["kind"] == "slide" for card in index["cards"])


def test_ingest_human_summary(deck_path, transcript_path, tmp_path, capsys):
    out = tmp_path / "index.json"
    assert entrypoint([
        "ingest", "--pdf", str(deck_path), "--transcript", str(transcript_path), "--out", str(out),
    ]) == 0
    assert capsys.readouterr().out.strip() == (
        f"indexed 3 slides, 11 segments, 3 notes (3 aligned), 4 cards -> {out}"
    )


def test_ingest_requires_a_source(capsys):
    assert entrypoint(["ingest"]) == 2
    assert "provide --pdf" in capsys.readouterr().err


def test_ingest_rejects_audio_plus_transcript(deck_path, transcript_path, capsys):
    assert entrypoint([
        "ingest", "--pdf", str(deck_path), "--audio", "lecture.wav",
        "--transcript", str(transcript_path),
    ]) == 2
    assert "not both" in capsys.readouterr().err


def test_ingest_missing_pdf(tmp_path, capsys):
    assert entrypoint(["ingest", "--pdf", str(tmp_path / "missing.pdf")]) == 2
    assert "cannot open PDF" in capsys.readouterr().err


def test_ask_errors(study_index, tmp_path, capsys):
    out = tmp_path / "index.json"
    out.write_text(json.dumps(study_index), encoding="utf-8")
    assert entrypoint(["ask", str(out), ""]) == 2
    assert "non-empty" in capsys.readouterr().err
    assert entrypoint(["ask", str(out), "index", "--top", "0"]) == 2
    assert "between" in capsys.readouterr().err
    assert entrypoint(["ask", str(tmp_path / "missing.json"), "index"]) == 2


def test_ask_with_no_matches(study_index, tmp_path, capsys):
    out = tmp_path / "index.json"
    out.write_text(json.dumps(study_index), encoding="utf-8")
    assert entrypoint(["ask", str(out), "zebra xylophone"]) == 0
    assert capsys.readouterr().out.strip() == "(no matching passages)"


def test_notes_and_cards_missing_index(tmp_path, capsys):
    assert entrypoint(["notes", str(tmp_path / "missing.json")]) == 2
    assert entrypoint(["cards", str(tmp_path / "missing.json")]) == 2
    capsys.readouterr()


def test_cards_limit_bounds(study_index, tmp_path, capsys):
    out = tmp_path / "index.json"
    out.write_text(json.dumps(study_index), encoding="utf-8")
    assert entrypoint(["cards", str(out), "--limit", "0"]) == 2
    assert "between 1 and 200" in capsys.readouterr().err
    assert entrypoint(["cards", str(out), "--limit", "201"]) == 2


def test_notes_stdout(study_index, tmp_path, capsys):
    out = tmp_path / "index.json"
    out.write_text(json.dumps(study_index), encoding="utf-8")
    assert entrypoint(["notes", str(out)]) == 0
    assert capsys.readouterr().out.startswith("# Lecture notes")


def test_transcribe_missing_audio(tmp_path, capsys):
    assert entrypoint(["transcribe", str(tmp_path / "nope.wav")]) == 2
    assert capsys.readouterr().err.startswith("error:")


def test_ingest_unknown_transcript(tmp_path, capsys):
    bad = tmp_path / "bad.json"
    bad.write_text("{broken", encoding="utf-8")
    assert entrypoint(["ingest", "--transcript", str(bad)]) == 2
    assert "not valid JSON" in capsys.readouterr().err


def test_outputs_avoid_undecodable_glyphs(study_index, tmp_path, capsys):
    out = tmp_path / "index.json"
    out.write_text(json.dumps(study_index), encoding="utf-8")
    entrypoint(["notes", str(out)])
    entrypoint(["demo"])
    captured = capsys.readouterr().out
    for glyph in ("•", "—", "…"):
        assert glyph not in captured
