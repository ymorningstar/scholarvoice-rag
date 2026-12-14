import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from scholarvoice.whisper import Transcriber


class FakeModel:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs
        self.calls = []

    def transcribe(self, samples, **kwargs):
        self.calls.append((samples, kwargs))
        segments = iter([
            SimpleNamespace(start=0.0, end=1.2, text="  hello world  "),
            SimpleNamespace(start=1.2, end=2.0, text="   "),
        ])
        return segments, SimpleNamespace(language="en", duration=2.0)


def test_transcriber_injects_its_model_factory(make_wav):
    created = []

    def factory(*args, **kwargs):
        created.append((args, kwargs))
        return FakeModel(*args, **kwargs)

    transcript = Transcriber(model_factory=factory).transcribe(make_wav(seconds=0.5))
    assert created[0][0] == ("tiny",)
    assert created[0][1] == {"device": "cpu", "compute_type": "int8"}
    assert transcript.language == "en"
    assert transcript.duration == 2.0
    assert [segment.text for segment in transcript.segments] == ["hello world"]


def test_transcriber_passes_16khz_samples_and_language(make_wav):
    model = FakeModel()
    Transcriber(model_factory=lambda *args, **kwargs: model).transcribe(
        make_wav(seconds=0.5, rate=44_100), language="en"
    )
    samples, kwargs = model.calls[0]
    assert abs(samples.size - 8_000) <= 4
    assert kwargs["language"] == "en"
    assert kwargs["vad_filter"] is True


def test_invalid_segments_are_dropped(make_wav):
    class BadModel(FakeModel):
        def transcribe(self, samples, **kwargs):
            return iter([
                SimpleNamespace(start=3.0, end=1.0, text="backwards"),
                SimpleNamespace(start=-1.0, end=2.0, text="negative"),
                SimpleNamespace(start=2.0, end=3.0, text="kept"),
            ]), SimpleNamespace(language="en", duration=3.0)

    transcript = Transcriber(model_factory=lambda *args, **kwargs: BadModel()).transcribe(
        make_wav(seconds=0.2)
    )
    assert [segment.text for segment in transcript.segments] == ["kept"]


def test_empty_audio_is_rejected_before_loading_a_model(make_wav):
    def factory(*args, **kwargs):
        raise AssertionError("model must not be created")

    with pytest.raises(ValueError, match="no samples"):
        Transcriber(model_factory=factory).transcribe(make_wav(seconds=0.0))


def test_model_is_lazy_and_cached(make_wav):
    created = []

    def factory(*args, **kwargs):
        created.append(1)
        return FakeModel()

    transcriber = Transcriber(model_factory=factory)
    assert transcriber._model is None
    transcriber.transcribe(make_wav(seconds=0.1))
    transcriber.transcribe(make_wav(seconds=0.1))
    assert len(created) == 1


@pytest.mark.integration
@pytest.mark.skipif(os.environ.get("SCHOLARVOICE_WHISPER") != "1", reason="set SCHOLARVOICE_WHISPER=1 to run real Whisper")
def test_real_whisper_transcribes_the_fixture():
    transcript = Transcriber().transcribe(Path(__file__).resolve().parents[1] / "examples" / "lecture.wav", language="en")
    assert transcript.language == "en"
    assert len(transcript.segments) >= 8
    joined = " ".join(segment.text for segment in transcript.segments).lower()
    assert "index" in joined and "planning" in joined
