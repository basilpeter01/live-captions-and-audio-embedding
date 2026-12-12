"""Timestamp-aware chunker for ./transcripts/*.txt files."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

TIMESTAMP_LINE_RE = re.compile(r"^\[(\d{2}:\d{2}:\d{2})\]\s*(.+)$")
HEADER_SEPARATOR = "-" * 20


@dataclass(frozen=True, slots=True)
class TranscriptChunk:
    """One searchable text segment with source file and timestamp metadata."""

    source_file: str
    file_hash: str
    chunk_index: int
    start_timestamp: str
    end_timestamp: str
    text: str


def compute_file_hash(path: Path) -> str:
    """Return SHA-256 hex digest of a transcript file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_transcript_lines(content: str) -> list[tuple[str, str]]:
    """Extract (HH:MM:SS, text) pairs, skipping the metadata header block if present."""
    lines = content.splitlines()
    start_idx = 0
    for idx, line in enumerate(lines[:20]):
        if line.strip().startswith(HEADER_SEPARATOR):
            start_idx = idx + 1
            break

    parsed: list[tuple[str, str]] = []
    last_ts = "00:00:00"
    for raw in lines[start_idx:]:
        stripped = raw.strip()
        if not stripped:
            continue
        match = TIMESTAMP_LINE_RE.match(stripped)
        if match:
            last_ts = match.group(1)
            text = " ".join(match.group(2).split())
            if text:
                parsed.append((last_ts, text))
        else:
            parsed.append((last_ts, " ".join(stripped.split())))
    return parsed


def chunk_transcript(
    path: Path,
    max_chars: int = 700,
    overlap_lines: int = 1,
) -> list[TranscriptChunk]:
    """Group timestamped transcript lines into overlapping chunks."""
    content = path.read_text(encoding="utf-8")
    entries = parse_transcript_lines(content)
    if not entries:
        return []

    file_hash = compute_file_hash(path)
    chunks: list[TranscriptChunk] = []
    idx = 0
    chunk_num = 0
    n = len(entries)

    while idx < n:
        cur_lines: list[tuple[str, str]] = []
        cur_len = 0
        cursor = idx

        while cursor < n:
            ts, txt = entries[cursor]
            line_repr = f"[{ts}] {txt}"
            added = len(line_repr) + (1 if cur_lines else 0)
            if cur_lines and (cur_len + added > max_chars):
                break
            cur_lines.append((ts, txt))
            cur_len += added
            cursor += 1

        chunk_text = "\n".join(f"[{ts}] {txt}" for ts, txt in cur_lines)
        chunks.append(
            TranscriptChunk(
                source_file=path.name,
                file_hash=file_hash,
                chunk_index=chunk_num,
                start_timestamp=cur_lines[0][0],
                end_timestamp=cur_lines[-1][0],
                text=chunk_text,
            )
        )
        chunk_num += 1

        if cursor >= n:
            break
        # Advance by at least 1 line even when a single line exceeds max_chars.
        next_idx = max(idx + 1, cursor - max(0, overlap_lines))
        idx = next_idx

    return chunks

