"""Tests for LiveChunker energy-based streaming segmentation."""

import struct

from audio_embedder.audio.vad import LiveChunker


def _pcm_tone(duration_sec: float, amplitude: int, sample_rate: int = 16000) -> bytes:
    n = int(duration_sec * sample_rate)
    return struct.pack(f"<{n}h", *([amplitude] * n))


def test_live_chunker_splits_on_silence_after_min_duration() -> None:
    chunker = LiveChunker(
        sample_rate=16000,
        min_chunk_sec=1.0,
        max_chunk_sec=5.0,
        silence_sec=0.4,
        silence_rms=200.0,
    )
    assert chunker.push(_pcm_tone(1.2, 2000)) is None
    chunk = chunker.push(_pcm_tone(0.5, 0))
    assert chunk is not None
    assert chunk.start_sec == 0.0
    assert abs(chunk.end_sec - 1.7) < 0.02


def test_live_chunker_forces_split_at_max_duration() -> None:
    chunker = LiveChunker(
        sample_rate=16000,
        min_chunk_sec=1.0,
        max_chunk_sec=3.0,
        silence_sec=0.5,
        silence_rms=200.0,
    )
    assert chunker.push(_pcm_tone(2.0, 1500)) is None
    chunk = chunker.push(_pcm_tone(1.2, 1500))
    assert chunk is not None
    assert abs(chunk.end_sec - 3.2) < 0.02

    # Subsequent flush starts at previous end_sec
    assert chunker.push(_pcm_tone(0.6, 1500)) is None
    tail = chunker.flush()
    assert tail is not None
    assert abs(tail.start_sec - chunk.end_sec) < 0.01

