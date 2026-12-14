from scholarvoice.ingest import build_index
from scholarvoice.notes import render_notes
from scholarvoice.slides import Slide


def test_notes_cover_every_slide(study_index):
    markdown = render_notes(study_index)
    for page, title in [(1, "Database Indexes"), (2, "B+Tree Lookups"), (3, "Query Planning")]:
        assert f"## Slide {page}: {title}" in markdown


def test_notes_include_bullets_and_evidence(study_index):
    markdown = render_notes(study_index)
    assert "- A B+tree keeps keys sorted inside fixed-size pages" in markdown
    assert "> - lecture 00:14-00:25" in markdown
    assert "(BM25 " in markdown


def test_notes_include_the_glossary(study_index):
    markdown = render_notes(study_index)
    assert "## Glossary from the recording" in markdown
    assert "An index is an auxiliary data structure" in markdown


def test_notes_without_speech_say_so():
    markdown = render_notes(build_index([Slide(1, "Only", "Only\n- bullet")], None, {}))
    assert "_No transcript evidence matched this slide._" in markdown
    assert "0 transcript segments" in markdown


def test_notes_header_uses_ascii_separators(study_index):
    first_line = render_notes(study_index).splitlines()[2]
    assert "|" in first_line
    assert "•" not in first_line
