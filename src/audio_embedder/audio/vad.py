"""Lightweight energy-based live audio chunker for streaming transcription."""

from __future__ import annotations

from dataclasses import dataclass

from audio_embedder.audio.capture import pcm_rms


@dataclass(frozen=True, slots=True)
class AudioChunk:
    """A slice of 16 kHz mono s16le PCM ready for transcription."""

    pcm_bytes: bytes
    start_sec: float
    end_sec: float


class LiveChunker:
    """Segments a continuous PCM stream at natural pauses or max duration bounds."""

    def __init__(
        self,
        sample_rate: int = 16000,
        min_chunk_sec: float = 2.5,
        max_chunk_sec: float = 7.5,
        silence_sec: float = 0.55,
        silence_rms: float = 220.0,
    ) -> None:
        self.sample_rate = sample_rate
        self.min_chunk_sec = min_chunk_sec
        self.max_chunk_sec = max_chunk_sec
        self.silence_sec = silence_sec
        self.silence_rms = silence_rms

        self._buffer = bytearray()
        self._chunk_start_sec = 0.0
        self._trailing_silence_sec = 0.0
        self._has_speech = False

    def _bytes_to_sec(self, byte_count: int) -> float:
        return byte_count / float(self.sample_rate * 2)

    def push(self, pcm_bytes: bytes, rms: float | None = None) -> AudioChunk | None:
        """Append PCM bytes and return a finalized chunk when ready."""
        if not pcm_bytes:
            return None

        level = pcm_rms(pcm_bytes) if rms is None else rms
        step_sec = self._bytes_to_sec(len(pcm_bytes))
        self._buffer.extend(pcm_bytes)

        if level > self.silence_rms:
            self._has_speech = True
            self._trailing_silence_sec = 0.0
        else:
            self._trailing_silence_sec += step_sec

        buf_sec = self._bytes_to_sec(len(self._buffer))
        should_flush = buf_sec >= self.max_chunk_sec or (
            buf_sec >= self.min_chunk_sec
            and self._has_speech
            and self._trailing_silence_sec >= self.silence_sec
        )
        if not should_flush:
            return None

        return self._emit()

    def flush(self) -> AudioChunk | None:
        """Emit any remaining buffered speech on stop."""
        if not self._buffer:
            return None
        if not self._has_speech and self._bytes_to_sec(len(self._buffer)) < 0.4:
            self._buffer.clear()
            return None
        return self._emit()

    def _emit(self) -> AudioChunk:
        payload = bytes(self._buffer)
        duration = self._bytes_to_sec(len(payload))
        start = self._chunk_start_sec
        end = start + duration

        self._buffer.clear()
        self._chunk_start_sec = end
        self._trailing_silence_sec = 0.0
        self._has_speech = False
        return AudioChunk(pcm_bytes=payload, start_sec=start, end_sec=end)

