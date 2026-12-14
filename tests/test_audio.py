from pathlib import Path

import numpy as np
import pytest

from scholarvoice.audio import TARGET_RATE, load_wav


def test_decode_mono_16khz(make_wav):
    samples = load_wav(make_wav(seconds=0.5, rate=TARGET_RATE))
    assert samples.dtype == np.float32
    assert samples.ndim == 1
    assert samples.size == 8_000
    assert np.max(np.abs(samples)) <= 1.0
    assert np.max(np.abs(samples)) > 0.2


def test_downsample_22khz_to_16khz(make_wav):
    samples = load_wav(make_wav(seconds=1.0, rate=22_050))
    assert abs(samples.size - 16_000) <= 2


def test_stereo_is_mixed_to_mono(make_wav):
    samples = load_wav(make_wav(seconds=0.25, channels=2))
    assert samples.ndim == 1
    assert np.max(np.abs(samples)) < 0.01


def test_8_bit_pcm_is_centred(make_wav):
    samples = load_wav(make_wav(seconds=0.25, width=1))
    assert samples.size > 0
    assert -1.0 <= samples.min() <= 1.0


def test_32_bit_pcm_decodes(make_wav):
    samples = load_wav(make_wav(seconds=0.25, width=4))
    assert samples.size > 0
    assert np.max(np.abs(samples)) <= 1.0


def test_empty_wav_returns_empty_array(make_wav):
    samples = load_wav(make_wav(seconds=0.0))
    assert samples.size == 0


def test_unsupported_sample_width(make_wav):
    with pytest.raises(ValueError, match="unsupported sample width"):
        load_wav(make_wav(width=3))


def test_non_wav_input_is_rejected(tmp_path: Path):
    path = tmp_path / "notes.txt"
    path.write_text("not audio", encoding="utf-8")
    with pytest.raises(ValueError, match="PCM WAV"):
        load_wav(path)


def test_directory_input_is_rejected(tmp_path: Path):
    with pytest.raises(ValueError, match="PCM WAV"):
        load_wav(tmp_path)
