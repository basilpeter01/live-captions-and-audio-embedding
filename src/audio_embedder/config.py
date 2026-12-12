"""Central configuration and CWD workspace directory resolution."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path


class CaptureMode(str, Enum):
    """Mutually exclusive transcription modes."""

    LIVE = "live"
    BATCH = "batch"


SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def sanitize_recording_name(raw_name: str, now: datetime | None = None) -> str:
    """Return a filesystem-safe base filename or a timestamped default."""
    cleaned = SAFE_NAME_RE.sub("_", raw_name.strip()).strip("._-")
    if cleaned:
        return cleaned[:80]
    stamp = (now or datetime.now()).strftime("%Y-%m-%d_%H-%M-%S")
    return stamp


def unique_base_name(
    base_name: str,
    recordings_dir: Path,
    transcripts_dir: Path,
) -> str:
    """Avoid overwriting existing .wav or .txt files by appending an index if needed."""
    candidate = base_name
    counter = 2
    while (recordings_dir / f"{candidate}.wav").exists() or (
        transcripts_dir / f"{candidate}.txt"
    ).exists():
        candidate = f"{base_name}_{counter}"
        counter += 1
    return candidate


@dataclass(slots=True)
class AppConfig:
    """Runtime settings anchored to the current working directory."""

    cwd: Path = field(default_factory=Path.cwd)
    sample_rate: int = 16000
    channels: int = 1

    # Official Systran CTranslate2 models for RTX 3050 (4 GB VRAM)
    live_model: str = "distil-small.en"
    batch_model: str = "distil-medium.en"
    compute_type: str = "int8_float16"
    device: str = "cuda"

    # Live chunking bounds (seconds)
    live_min_chunk_sec: float = 2.5
    live_max_chunk_sec: float = 7.5
    live_silence_sec: float = 0.55
    live_silence_rms: float = 220.0

    # Manual CPU embeddings + LanceDB settings
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_cache_dir: Path = field(default_factory=lambda: Path.home() / ".cache" / "fastembed")
    rag_chunk_max_chars: int = 700
    rag_chunk_overlap_lines: int = 1
    rag_min_score: float = 0.65

    @property
    def recordings_dir(self) -> Path:
        return self.cwd / "recordings"

    @property
    def transcripts_dir(self) -> Path:
        return self.cwd / "transcripts"

    @property
    def embeds_dir(self) -> Path:
        # Never created automatically; only populated by explicit manual indexing.
        return self.cwd / "embeds"

    def ensure_capture_dirs(self) -> None:
        """Create recordings/ and transcripts/ folders (leaving embeds/ untouched)."""
        self.recordings_dir.mkdir(parents=True, exist_ok=True)
        self.transcripts_dir.mkdir(parents=True, exist_ok=True)

