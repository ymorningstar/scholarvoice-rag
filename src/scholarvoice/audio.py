"""Decode PCM WAV files to the 16 kHz mono float32 array Whisper expects.

faster-whisper normally shells out to PyAV for decoding. That path is not used
here: the installed PyAV/faster-whisper pair can disagree about keyword
arguments, and a lecture recording is usually a plain WAV anyway. Decoding
16-bit PCM ourselves is small, dependency-light, and easy to test.
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

TARGET_RATE = 16_000
SUPPORTED_WIDTHS = {1: np.uint8, 2: np.int16, 4: np.int32}
SCALES = {1: 128.0, 2: 32_768.0, 4: 2_147_483_648.0}
MAX_SECONDS = 4 * 60 * 60


def load_wav(path: str | Path) -> np.ndarray:
    """Return mono float32 samples in [-1, 1] at 16 kHz."""
    try:
        with wave.open(str(path), "rb") as handle:
            channels = handle.getnchannels()
            width = handle.getsampwidth()
            rate = handle.getframerate()
            frames = handle.getnframes()
            if rate <= 0 or channels <= 0:
                raise ValueError("invalid WAV header")
            if width not in SUPPORTED_WIDTHS:
                raise ValueError(f"unsupported sample width: {width} bytes (PCM 8/16/32 only)")
            duration = frames / rate
            if duration > MAX_SECONDS:
                raise ValueError(f"audio exceeds {MAX_SECONDS // 3600} hours")
            raw = handle.readframes(frames)
    except (wave.Error, OSError) as exc:
        raise ValueError(f"not a readable PCM WAV file: {exc}") from exc

    samples = np.frombuffer(raw, dtype=SUPPORTED_WIDTHS[width]).astype(np.float32)
    samples /= SCALES[width]
    if width == 1:
        samples -= 1.0
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    if rate != TARGET_RATE:
        if samples.size == 0:
            return np.zeros(0, dtype=np.float32)
        positions = np.linspace(0.0, samples.size - 1, int(samples.size * TARGET_RATE / rate))
        samples = np.interp(positions, np.arange(samples.size), samples).astype(np.float32)
    return np.ascontiguousarray(samples, dtype=np.float32)
