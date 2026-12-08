"""Tests for config naming, directory behavior, and collision handling."""

from datetime import datetime
from pathlib import Path

from audio_embedder.config import (
    AppConfig,
    sanitize_recording_name,
    unique_base_name,
)


def test_sanitize_recording_name_custom_and_fallback() -> None:
    fixed = datetime(2026, 12, 8, 14, 30, 5)
    assert sanitize_recording_name("  CS101: Graphs / Trees! ", now=fixed) == "CS101_Graphs_Trees"
    assert sanitize_recording_name("", now=fixed) == "2026-12-08_14-30-05_lecture"
    assert sanitize_recording_name("...", now=fixed) == "2026-12-08_14-30-05_lecture"


def test_unique_base_name_avoids_collisions(tmp_path: Path) -> None:
    rec = tmp_path / "recordings"
    txt = tmp_path / "transcripts"
    rec.mkdir()
    txt.mkdir()

    assert unique_base_name("lecture", rec, txt) == "lecture"
    (rec / "lecture.wav").write_bytes(b"")
    assert unique_base_name("lecture", rec, txt) == "lecture_2"
    (txt / "lecture_2.txt").write_text("", encoding="utf-8")
    assert unique_base_name("lecture", rec, txt) == "lecture_3"


def test_ensure_capture_dirs_leaves_embeds_untouched(tmp_path: Path) -> None:
    cfg = AppConfig(cwd=tmp_path)
    cfg.ensure_capture_dirs()
    assert cfg.recordings_dir.is_dir()
    assert cfg.transcripts_dir.is_dir()
    assert not cfg.embeds_dir.exists()

