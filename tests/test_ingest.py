import json
from pathlib import Path

import pytest

from scholarvoice.ingest import align_slides, build_index, load_index, save_index
from scholarvoice.retrieval import BM25
from scholarvoice.slides import Slide
from scholarvoice.transcript import Segment, Transcript


def test_alignment_links_every_slide(study_index):
    notes = study_index["notes"]
    assert len(notes) == 3
    assert all(note["evidence"] for note in notes)
    assert [note["page"] for note in notes] == [1, 2, 3]


def test_alignment_merges_adjacent_segments(study_index):
    first = study_index["notes"][0]["evidence"][0]
    assert first["start"] == 0
    assert first["end"] == 10
    assert "speeds up lookups" in first["text"]
    assert first["citation"] == "lecture 00:00-00:10"


def test_alignment_matches_btree_slide(study_index):
    second = study_index["notes"][1]["evidence"][0]
    assert second["start"] == 14
    assert second["citation"] == "lecture 00:14-00:25"
    assert "plus tree" in second["text"]


def test_alignment_without_speech_is_empty(slides):
    index = build_index(slides, None, {})
    assert index["segments"] == []
    assert index["cards"] and all(card["kind"] == "slide" for card in index["cards"])
    assert all(note["evidence"] == [] for note in index["notes"])


def test_alignment_without_slides_is_empty(transcript):
    index = build_index([], transcript, {})
    assert index["notes"] == []
    assert index["segments"]


def test_alignment_skips_irrelevant_slides():
    notes = align_slides(
        [Slide(1, "Quantum Chromodynamics", "Quantum Chromodynamics\n- Gluon interactions")],
        [Segment(0, 3, "An index is an auxiliary data structure for lookups.")],
    )
    assert notes[0]["evidence"] == []


def test_index_metadata_and_counts(study_index, slides, transcript):
    assert study_index["version"] == 1
    assert study_index["metadata"]["pdf"] == "examples/deck.pdf"
    assert study_index["duration"] == pytest.approx(transcript.duration)
    assert len(study_index["slides"]) == len(slides)
    assert len(study_index["segments"]) == len(transcript.segments)


def test_save_and_load_round_trip(study_index, tmp_path: Path):
    path = tmp_path / "index.json"
    save_index(study_index, path)
    loaded = load_index(path)
    assert loaded == study_index


def test_load_rejects_bad_json(tmp_path: Path):
    path = tmp_path / "index.json"
    path.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(ValueError, match="must be a JSON object"):
        load_index(path)
    path.write_text("{broken", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        load_index(path)


def test_load_rejects_unknown_versions(study_index, tmp_path: Path):
    payload = dict(study_index, version=99)
    path = tmp_path / "index.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported index version"):
        load_index(path)


@pytest.mark.parametrize("key", ["slides", "segments", "notes", "cards"])
def test_load_requires_all_sections(study_index, tmp_path: Path, key: str):
    payload = dict(study_index)
    payload.pop(key)
    path = tmp_path / "index.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match=key):
        load_index(path)


def test_load_validates_rows(study_index, tmp_path: Path):
    payload = dict(study_index)
    payload["slides"] = [{"page": "one"}]
    path = tmp_path / "index.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="integer page"):
        load_index(path)


def test_repeating_a_title_biases_retrieval_toward_it():
    documents = ["Index lookup strategies", "Sorted pages arranged on disk"]
    plain = BM25(documents).scores("Index Lookup sorted pages")
    weighted = BM25(documents).scores("Index Lookup Index Lookup sorted pages")
    assert weighted[0] > weighted[1] > 0
    assert weighted[0] > plain[0]


def test_boolean_pages_are_rejected(study_index, tmp_path: Path):
    payload = dict(study_index)
    payload["slides"] = [{"page": True, "title": "x", "text": "x"}]
    path = tmp_path / "index.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="integer page"):
        load_index(path)


def test_transcript_segments_are_trimmed():
    transcript = Transcript(language="en", duration=2, segments=[Segment(0, 2, " text ")])
    index = build_index([], transcript, {})
    assert index["segments"][0]["text"] == "text"
