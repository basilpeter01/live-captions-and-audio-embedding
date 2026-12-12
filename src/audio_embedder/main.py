"""Application entry point launching the GUI or manual RAG CLI commands."""

from __future__ import annotations

import argparse
import ctypes
import os
import signal
import sys

from audio_embedder.config import AppConfig
from audio_embedder.rag.store import VectorStore


def _check_x11_deps() -> bool:
    """Verify libxcb-cursor.so.0 is present when launching on X11 (required by Qt >= 6.5)."""
    qpa = os.environ.get("QT_QPA_PLATFORM", "")
    if qpa and qpa != "xcb":
        return True
    if os.environ.get("DISPLAY") or qpa == "xcb":
        try:
            ctypes.CDLL("libxcb-cursor.so.0")
        except OSError:
            print(
                "Missing system library 'libxcb-cursor0' required by PySide6 on X11.\n"
                "Install it with:\n"
                "  sudo apt update && sudo apt install -y libxcb-cursor0",
                file=sys.stderr,
            )
            return False
    return True


def _run_gui() -> int:
    if not _check_x11_deps():
        return 1

    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    from audio_embedder.controller import SessionController
    from audio_embedder.ui.floating_pill import FloatingPillWindow
    from audio_embedder.ui.theme import APP_STYLESHEET
    from audio_embedder.ui.workspace_window import WorkspaceWindow

    app = QApplication(sys.argv)
    app.setApplicationName("Audio Embedder")
    app.setQuitOnLastWindowClosed(False)
    app.setStyleSheet(APP_STYLESHEET)

    controller = SessionController(AppConfig())
    pill = FloatingPillWindow(controller)
    workspace = WorkspaceWindow(controller)

    def show_workspace() -> None:
        pill.hide_all()
        workspace.showMaximized()
        workspace.raise_()
        workspace.activateWindow()

    def show_pill() -> None:
        workspace.hide()
        pill.show_with_captions_if_active()

    shutting_down = False

    def quit_app() -> None:
        nonlocal shutting_down
        if shutting_down:
            return
        shutting_down = True
        controller.shutdown()
        pill.caption_bar.close()
        pill.hide()
        workspace.allow_close_and_close()
        app.quit()

    pill.expand_requested.connect(show_workspace)
    pill.close_requested.connect(quit_app)
    workspace.collapse_requested.connect(show_pill)
    workspace.close_requested.connect(quit_app)

    signal.signal(signal.SIGINT, lambda *_: quit_app())
    sig_timer = QTimer(app)
    sig_timer.setInterval(250)
    sig_timer.timeout.connect(lambda: None)
    sig_timer.start()
    app.aboutToQuit.connect(controller.shutdown)

    pill.place_default()
    pill.show_with_captions_if_active()
    return app.exec()


def _build_store(cfg: AppConfig) -> VectorStore:
    return VectorStore(
        transcripts_dir=cfg.transcripts_dir,
        embeds_dir=cfg.embeds_dir,
        model_name=cfg.embedding_model,
        cache_dir=cfg.embedding_cache_dir,
        max_chars=cfg.rag_chunk_max_chars,
        overlap_lines=cfg.rag_chunk_overlap_lines,
    )


def _run_index_cli() -> int:
    store = _build_store(AppConfig())
    summary = store.index_transcripts(on_progress=print)
    print(
        f"Done: indexed={summary.indexed_files}, skipped={summary.skipped_files}, "
        f"removed={summary.removed_files}, added_chunks={summary.added_chunks}, "
        f"total_chunks={summary.total_chunks}"
    )
    return 0


def _run_search_cli(query: str, top_k: int) -> int:
    cfg = AppConfig()
    store = _build_store(cfg)
    results = store.search(query, top_k=top_k, min_score=cfg.rag_min_score)
    if not results:
        print("No matching chunks found. Run `audio-embedder index` after recording transcripts.")
        return 0
    for idx, res in enumerate(results, start=1):
        print(
            f"#{idx} [{res.source_file} @ {res.start_timestamp} - {res.end_timestamp}] "
            f"(score={res.score:.2f})"
        )
        print(res.text)
        print("-" * 60)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="audio-embedder",
        description="Floating lecture audio-to-notes utility with manual LanceDB search.",
    )
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("index", help="Manually index ./transcripts/*.txt into ./embeds/lancedb")
    search_p = sub.add_parser("search", help="Search ./embeds/lancedb without an LLM")
    search_p.add_argument("query", help="Topic or question to search")
    search_p.add_argument("--top-k", type=int, default=5, help="Maximum chunks to return")

    args = parser.parse_args(argv)
    if args.command == "index":
        return _run_index_cli()
    if args.command == "search":
        return _run_search_cli(args.query, args.top_k)
    return _run_gui()


if __name__ == "__main__":
    raise SystemExit(main())
