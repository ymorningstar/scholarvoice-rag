from scholarvoice.cards import build_cards
from scholarvoice.slides import Slide
from scholarvoice.transcript import Segment


def test_definition_card_from_clean_speech():
    cards = build_cards([], [Segment(0, 5, "An index is an auxiliary data structure that speeds up lookups.")])
    assert len(cards) == 1
    card = cards[0]
    assert card["kind"] == "definition"
    assert card["front"] == 'What does "index" mean?'
    assert card["citation"] == "lecture 00:00-00:05"


def test_conditional_sentences_are_not_definitions():
    cards = build_cards(
        [],
        [Segment(10, 15, "If statistics are stale, the estimate is wrong and the plan can be slow.")],
    )
    assert cards == []


def test_slide_cards_use_the_first_bullets():
    slide = Slide(4, "B+Tree Lookups", "B+Tree Lookups\n- Sorted pages\n- Leaves hold entries\n- Log cost")
    cards = build_cards([slide], [])
    assert len(cards) == 1
    assert cards[0]["kind"] == "slide"
    assert cards[0]["back"] == "Sorted pages; Leaves hold entries; Log cost"
    assert cards[0]["citation"] == "slides p.4"


def test_slide_without_bullets_is_skipped():
    assert build_cards([Slide(1, "Page 1", "Page 1")], []) == []


def test_duplicate_cards_are_removed():
    segment = Segment(0, 5, "A cache is a fast storage layer for repeated reads.")
    cards = build_cards([], [segment, segment])
    assert len(cards) == 1


def test_fixture_cards_cover_definitions_and_slides(study_index):
    cards = study_index["cards"]
    kinds = [card["kind"] for card in cards]
    assert kinds.count("slide") == 3
    assert kinds.count("definition") == 1
    assert all(card["front"] for card in cards)
    assert all(card["back"] for card in cards)
