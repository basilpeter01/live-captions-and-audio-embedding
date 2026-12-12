"""Tests for timestamp-aware transcript chunking."""

from pathlib import Path

from audio_embedder.rag.chunker import chunk_transcript, parse_transcript_lines


def test_parse_transcript_lines_skips_header_and_handles_plain_text() -> None:
    content = (
        "Title: demo\n"
        "Date: 2026-12-08 15:00:00\n"
        "Mode: Live\n"
        "------------------------------------------------------------\n\n"
        "[00:00:05] Welcome to lecture one.\n"
        "Continuation without timestamp.\n"
        "[00:00:18] Today we cover vectors.\n"
    )
    parsed = parse_transcript_lines(content)
    assert parsed == [
        ("00:00:05", "Welcome to lecture one."),
        ("00:00:05", "Continuation without timestamp."),
        ("00:00:18", "Today we cover vectors."),
    ]


def test_chunk_transcript_preserves_timestamps_and_overlap(tmp_path: Path) -> None:
    path = tmp_path / "lecture.txt"
    path.write_text(
        "Title: lecture\n"
        "------------------------------------------------------------\n\n"
        "[00:00:01] First sentence about neural networks and weights.\n"
        "[00:00:10] Second sentence about activation functions.\n"
        "[00:00:20] Third sentence about backpropagation gradients.\n",
        encoding="utf-8",
    )

    chunks = chunk_transcript(path, max_chars=125, overlap_lines=1)
    assert len(chunks) >= 2
    assert chunks[0].source_file == "lecture.txt"
    assert chunks[0].start_timestamp == "00:00:01"
    assert chunks[-1].end_timestamp == "00:00:20"
    assert len(chunks[0].file_hash) == 64
    # Overlap carries the boundary line into the next chunk
    last_line_first = chunks[0].text.splitlines()[-1]
    assert last_line_first in chunks[1].text


def test_chunk_transcript_empty_returns_no_chunks(tmp_path: Path) -> None:
    path = tmp_path / "empty.txt"
    path.write_text("Title: empty\n------------------------------------------------------------\n\n", encoding="utf-8")
    assert chunk_transcript(path) == []

