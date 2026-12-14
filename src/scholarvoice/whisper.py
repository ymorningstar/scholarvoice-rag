"""faster-whisper transcription with an explicitly injectable model factory."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from scholarvoice.audio import load_wav
from scholarvoice.transcript import Segment, Transcript

DEFAULT_MODEL = "tiny"


class Transcriber:
    def __init__(
        self,
        model_size: str = DEFAULT_MODEL,
        device: str = "cpu",
        compute_type: str = "int8",
        model_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self._factory = model_factory
        self._model: Any = None

    def _get_model(self) -> Any:
        if self._model is None:
            if self._factory is None:
                from faster_whisper import WhisperModel

                self._model = WhisperModel(
                    self.model_size, device=self.device, compute_type=self.compute_type
                )
            else:
                self._model = self._factory(
                    self.model_size, device=self.device, compute_type=self.compute_type
                )
        return self._model

    def transcribe(self, audio_path: str | Path, language: str | None = None) -> Transcript:
        samples = load_wav(audio_path)
        if samples.size == 0:
            raise ValueError("audio contains no samples")
        segments, info = self._get_model().transcribe(
            samples,
            language=language,
            vad_filter=True,
            beam_size=5,
        )
        collected: list[Segment] = []
        for row in segments:
            text = str(row.text).strip()
            start = float(row.start)
            end = float(row.end)
            if not text or end < start or start < 0:
                continue
            collected.append(Segment(start=start, end=end, text=text))
        return Transcript(
            language=getattr(info, "language", language or "unknown"),
            duration=float(getattr(info, "duration", samples.size / 16_000)),
            segments=collected,
        )
