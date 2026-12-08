"""Tests for TranscriptWriter header, timestamp formatting, and finalization."""

from datetime import datetime
from pathlib import Path

from audio_embedder.transcribe.writer import TranscriptWriter, format_timestamp


def test_format_timestamp() -> None:
    assert format_timestamp(0) == "00:00:00"
    assert format_timestamp(65.4) == "00:01:05"
    assert format_timestamp(3661) == "01:01:01"


def test_transcript_writer_streams_and_finalizes(tmp_path: Path) -> None:
    out = tmp_path / "transcripts" / "demo.txt"
    writer = TranscriptWriter(
        path=out,
        title="demo",
        mode="Live",
        model_name="distil-small.en",
        audio_filename="demo.wav",
        created_at=datetime(2026, 12, 8, 14, 30, 0),
    )
    assert "Duration: in progress" in out.read_text(encoding="utf-8")

    line = writer.append_segment(12.2, "  Hello   world  ")
    assert line == "[00:00:12] Hello world"
    assert writer.append_segment(15.0, "   ") is None

    writer.finalize(75.0)
    final = out.read_text(encoding="utf-8")
    assert "Duration: 00:01:15" in final
    assert "[00:00:12] Hello world\n" in final

