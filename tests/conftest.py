import wave
from pathlib import Path

import numpy as np
import pytest

from scholarvoice.ingest import build_index
from scholarvoice.slides import extract_slides
from scholarvoice.transcript import load_transcript

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = PROJECT_ROOT / "examples"


@pytest.fixture(scope="session")
def deck_path() -> Path:
    path = EXAMPLES / "deck.pdf"
    assert path.is_file(), f"missing slide deck at {path}"
    return path


@pytest.fixture(scope="session")
def transcript_path() -> Path:
    path = EXAMPLES / "lecture-transcript.json"
    assert path.is_file(), f"missing transcript at {path}"
    return path


@pytest.fixture(scope="session")
def slides(deck_path: Path):
    return extract_slides(deck_path)


@pytest.fixture(scope="session")
def transcript(transcript_path: Path):
    return load_transcript(transcript_path)


@pytest.fixture(scope="session")
def study_index(slides, transcript):
    return build_index(slides, transcript, {"pdf": "examples/deck.pdf"})


@pytest.fixture()
def make_wav(tmp_path: Path):
    def _make(
        name: str = "clip.wav",
        *,
        seconds: float = 1.0,
        rate: int = 16_000,
        channels: int = 1,
        width: int = 2,
    ) -> Path:
        frames = int(seconds * rate)
        timeline = np.linspace(0.0, 1.0, frames, endpoint=False)
        left = (0.4 * np.sin(2 * np.pi * 440 * timeline)).astype(np.float32)
        right = -left
        stacked = np.stack([left, right]) if channels == 2 else left[None, :]
        signal = stacked.T.reshape(-1)
        if width == 1:
            data = np.clip(signal * 127 + 128, 0, 255).astype(np.uint8)
            raw = data.tobytes()
        elif width == 2:
            raw = (signal * 32_767).astype("<i2").tobytes()
        elif width == 4:
            raw = (signal * 2_147_483_647).astype("<i4").tobytes()
        else:
            raw = np.zeros(frames * channels * width, dtype=np.uint8).tobytes()
        path = tmp_path / name
        with wave.open(str(path), "wb") as handle:
            handle.setnchannels(channels)
            handle.setsampwidth(width)
            handle.setframerate(rate)
            handle.writeframes(raw)
        return path

    return _make
