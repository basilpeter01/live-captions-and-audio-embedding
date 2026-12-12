"""Timestamped plain-text transcript writer for ./transcripts/*.txt."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path


def format_timestamp(seconds: float) -> str:
    """Format elapsed seconds as HH:MM:SS."""
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


class TranscriptWriter:
    """Streams timestamped segments to a .txt file with a clean metadata header."""

    def __init__(
        self,
        path: Path,
        title: str,
        mode: str,
        model_name: str,
        audio_filename: str,
        created_at: datetime | None = None,
    ) -> None:
        self.path = path
        self.title = title
        self.mode = mode
        self.model_name = model_name
        self.audio_filename = audio_filename
        self.created_at = created_at or datetime.now()
        self._segment_count = 0

        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._write_header(duration_str="in progress")

    def _build_header(self, duration_str: str) -> str:
        lines = [
            f"Title: {self.title}",
            f"Date: {self.created_at.strftime('%Y-%m-%d %H:%M:%S')}",
            f"Mode: {self.mode}",
            f"Model: {self.model_name}",
            f"Audio: {self.audio_filename}",
            f"Duration: {duration_str}",
            "-" * 60,
            "",
        ]
        return "\n".join(lines)

    def _write_header(self, duration_str: str) -> None:
        self.path.write_text(self._build_header(duration_str), encoding="utf-8")

    def append_segment(self, start_sec: float, text: str) -> str | None:
        """Append one timestamped line and flush immediately to disk."""
        cleaned = " ".join(text.strip().split())
        if not cleaned:
            return None
        line = f"[{format_timestamp(start_sec)}] {cleaned}"
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()
        self._segment_count += 1
        return line

    def finalize(self, duration_sec: float) -> None:
        """Rewrite the header Duration field once recording/transcription completes."""
        if not self.path.exists():
            return
        content = self.path.read_text(encoding="utf-8")
        marker = "\n" + ("-" * 60) + "\n"
        if marker in content:
            _, body = content.split(marker, 1)
            body = body.lstrip("\n")
        else:
            body = content
        header = self._build_header(format_timestamp(duration_sec))
        self.path.write_text(header + body, encoding="utf-8")

