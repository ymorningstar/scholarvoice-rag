import json
from pathlib import Path

import pytest

from scholarvoice.transcript import (
    Segment,
    Transcript,
    format_timestamp,
    load_transcript,
    parse_transcript,
    save_transcript,
)


def test_fixture_transcript_shape(transcript):
    assert transcript.language == "en"
    assert len(transcript.segments) == 11
    assert transcript.duration == pytest.approx(43.467)
    assert transcript.segments[0].text.startswith("Today we will look at database indexes")


def test_parse_and_round_trip(tmp_path: Path):
    payload = {
        "language": "ar",
        "duration": 12.5,
        "segments": [
            {"start": 0, "end": 4.5, "text": "  الفهرس يسرع البحث  "},
            {"start": 4.5, "end": 9, "text": "شجرة B تقسم الصفحات"},
        ],
    }
    parsed = parse_transcript(payload)
    assert parsed.segments[0].text == "الفهرس يسرع البحث"
    path = tmp_path / "t.json"
    save_transcript(parsed, path)
    reloaded = load_transcript(path)
    assert reloaded.to_dict() == parsed.to_dict()


def test_duration_is_inferred_when_missing():
    parsed = parse_transcript({"segments": [{"start": 2, "end": 6, "text": "hello there"}]})
    assert parsed.duration == pytest.approx(6.0)
    assert parsed.language == "unknown"


@pytest.mark.parametrize("payload", [None, [], "text", {}])
def test_invalid_shapes_are_rejected(payload):
    with pytest.raises(ValueError):
        parse_transcript(payload)


@pytest.mark.parametrize(
    "segment",
    [
        {"start": "0", "end": 1, "text": "x"},
        {"start": 0, "end": 1, "text": ""},
        {"start": 3, "end": 1, "text": "backwards"},
        {"start": -1, "end": 1, "text": "negative"},
        {"start": True, "end": 1, "text": "boolean"},
        {"start": 0, "end": 1},
    ],
)
def test_invalid_segments_are_rejected(segment):
    with pytest.raises(ValueError):
        parse_transcript({"segments": [segment]})


def test_overlapping_segments_are_rejected():
    with pytest.raises(ValueError, match="overlaps"):
        parse_transcript({
            "segments": [
                {"start": 0, "end": 5, "text": "one"},
                {"start": 4, "end": 8, "text": "two"},
            ]
        })


def test_invalid_json_is_reported(tmp_path: Path):
    path = tmp_path / "broken.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        load_transcript(path)


def test_save_is_utf8_and_pretty(tmp_path: Path):
    transcript = Transcript(language="en", duration=2.0, segments=[Segment(0, 2, "مرحبا")])
    path = tmp_path / "out.json"
    save_transcript(transcript, path)
    text = path.read_text(encoding="utf-8")
    assert json.loads(text)["segments"][0]["text"] == "مرحبا"
    assert text.endswith("\n")


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [(0, "00:00"), (65, "01:05"), (600, "10:00"), (3661, "01:01:01"), (-4, "00:00")],
)
def test_timestamp_formatting(seconds, expected):
    assert format_timestamp(seconds) == expected
