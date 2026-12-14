import pytest

from scholarvoice.ask import SNIPPET_CHARS, ask


def test_ask_returns_the_spoken_answer_first(study_index):
    results = ask(study_index, "Why can a query plan become slow?", 3)
    assert results
    top = results[0]
    assert top["kind"] == "transcript"
    assert top["citation"] == "lecture 00:34-00:39"
    assert "statistics are stale" in top["snippet"]
    assert top["score"] > 0
    assert top["start"] == 34.0 and top["end"] == 39.0
    assert {"plan", "slow"} <= set(top["matched_terms"])


def test_slide_results_have_no_seek_offsets(study_index):
    slide = next(result for result in ask(study_index, "Query Planning", 10) if result["kind"] == "slide")
    assert slide["start"] is None and slide["end"] is None
    assert slide["matched_terms"]


def test_ask_mixes_slide_and_transcript_units(study_index):
    results = ask(study_index, "B plus tree internal nodes leaves", 5)
    kinds = {result["kind"] for result in results}
    assert kinds == {"slide", "transcript"}
    citations = {result["citation"] for result in results}
    assert "slides p.2" in citations


def test_ask_respects_top(study_index):
    assert len(ask(study_index, "index lookup planning statistics tree", 2)) == 2


def test_ask_without_matches_returns_empty(study_index):
    assert ask(study_index, "zebra xylophone", 5) == []


def test_ask_on_empty_index_returns_empty():
    assert ask({"slides": [], "segments": []}, "anything") == []


def test_snippets_are_bounded(study_index):
    for result in ask(study_index, "index statistics planner lookup tree", 25):
        assert len(result["snippet"]) <= SNIPPET_CHARS
        assert "…" not in result["snippet"]


@pytest.mark.parametrize("top", [0, 26, -1, True, 2.5])
def test_invalid_top_is_rejected(study_index, top):
    with pytest.raises(ValueError, match="between"):
        ask(study_index, "index", top)


@pytest.mark.parametrize("query", ["", "   ", None])
def test_invalid_query_is_rejected(study_index, query):
    with pytest.raises(ValueError, match="non-empty"):
        ask(study_index, query)


def test_ranking_is_stable(study_index):
    query = "index lookup planner"
    assert ask(study_index, query, 10) == ask(study_index, query, 10)
