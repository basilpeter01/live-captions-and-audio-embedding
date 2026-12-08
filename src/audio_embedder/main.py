"""Application entry point launching the floating X11 pill and expandable workspace."""

from __future__ import annotations

import ctypes
import os
import signal
import sys

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication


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

from audio_embedder.config import AppConfig
from audio_embedder.controller import SessionController
from audio_embedder.ui.floating_pill import FloatingPillWindow
from audio_embedder.ui.theme import APP_STYLESHEET
from audio_embedder.ui.workspace_window import WorkspaceWindow


def main() -> int:
    if not _check_x11_deps():
        return 1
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
    # Allow Python signal handlers (Ctrl+C) to fire promptly inside Qt's C++ event loop.
    sig_timer = QTimer(app)
    sig_timer.setInterval(250)
    sig_timer.timeout.connect(lambda: None)
    sig_timer.start()
    app.aboutToQuit.connect(controller.shutdown)

    pill.place_default()
    pill.show_with_captions_if_active()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
