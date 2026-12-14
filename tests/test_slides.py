from pathlib import Path

import pymupdf
import pytest

from scholarvoice.slides import extract_slides


def test_fixture_deck_extracts_three_slides(slides):
    assert [slide.page for slide in slides] == [1, 2, 3]
    assert [slide.title for slide in slides] == ["Database Indexes", "B+Tree Lookups", "Query Planning"]
    assert slides[0].bullets() == [
        "An index is an auxiliary data structure that speeds up lookups",
        "Indexes trade write cost and disk space for read speed",
        "The planner chooses an index when selectivity is high",
    ]


def test_bullet_prefixes_are_removed(tmp_path: Path):
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "Title", fontsize=18)
    for offset, bullet in enumerate(["- first", "* second", "+ third", "plain"]):
        page.insert_text((72, 120 + offset * 20), bullet, fontsize=12)
    path = tmp_path / "deck.pdf"
    document.save(path)
    document.close()
    slide = extract_slides(path)[0]
    assert slide.title == "Title"
    assert slide.bullets() == ["first", "second", "third", "plain"]


def test_blank_page_gets_a_placeholder_title(tmp_path: Path):
    document = pymupdf.open()
    document.new_page()
    path = tmp_path / "blank.pdf"
    document.save(path)
    document.close()
    slides = extract_slides(path)
    assert len(slides) == 1
    assert slides[0].title == "Page 1"
    assert slides[0].bullets() == []


def test_missing_file_is_reported(tmp_path: Path):
    with pytest.raises(ValueError, match="cannot open PDF"):
        extract_slides(tmp_path / "missing.pdf")


def test_encrypted_pdf_is_refused(tmp_path: Path):
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "Secret", fontsize=14)
    path = tmp_path / "locked.pdf"
    document.save(
        path,
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        owner_pw="owner-pass",
        user_pw="user-pass",
    )
    document.close()
    with pytest.raises(ValueError, match="encrypted"):
        extract_slides(path)
