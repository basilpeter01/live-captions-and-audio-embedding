"""Compact draggable X11 floating pill window with live/batch & caption controls."""

from __future__ import annotations

from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtGui import QCloseEvent, QMouseEvent
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from audio_embedder.config import CaptureMode
from audio_embedder.controller import SessionController
from audio_embedder.ui.caption_bar import CaptionBar


class FloatingPillWindow(QWidget):
    """Always-on-top compact pill showing Live/Batch recording, captions, and expand toggle."""

    expand_requested = Signal()
    close_requested = Signal()

    def __init__(self, controller: SessionController, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.controller = controller
        self._drag_offset: QPoint | None = None
        self._captions_enabled = True

        self.setWindowTitle("Audio Embedder")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

        self.caption_bar = CaptionBar()

        outer = QVBoxLayout(self)
        outer.setContentsMargins(4, 4, 4, 4)

        self._card = QFrame()
        self._card.setObjectName("FloatingPillCard")
        row = QHBoxLayout(self._card)
        row.setContentsMargins(12, 7, 10, 7)
        row.setSpacing(8)

        self._grip = QLabel("⋮⋮")
        self._grip.setStyleSheet("color: #6e7681; font-size: 14px; font-weight: 700;")
        self._grip.setToolTip("Drag floating widget")
        row.addWidget(self._grip)

        self._live_btn = QPushButton("Live")
        self._live_btn.setObjectName("ModeBtn")
        self._live_btn.setCheckable(True)
        self._live_btn.setChecked(True)
        self._live_btn.clicked.connect(lambda: self.controller.set_mode(CaptureMode.LIVE))

        self._batch_btn = QPushButton("Batch")
        self._batch_btn.setObjectName("ModeBtn")
        self._batch_btn.setCheckable(True)
        self._batch_btn.clicked.connect(lambda: self.controller.set_mode(CaptureMode.BATCH))

        self._mode_group = QButtonGroup(self)
        self._mode_group.setExclusive(True)
        self._mode_group.addButton(self._live_btn)
        self._mode_group.addButton(self._batch_btn)

        row.addWidget(self._live_btn)
        row.addWidget(self._batch_btn)

        self._rec_btn = QPushButton("● Rec")
        self._rec_btn.setObjectName("RecordBtn")
        self._rec_btn.clicked.connect(self._toggle_record)
        row.addWidget(self._rec_btn)

        self._timer_label = QLabel("00:00:00")
        self._timer_label.setStyleSheet(
            "font-family: monospace; font-size: 12px; color: #c9d1d9; min-width: 58px;"
        )
        row.addWidget(self._timer_label)

        self._cc_btn = QPushButton("CC")
        self._cc_btn.setObjectName("IconBtn")
        self._cc_btn.setCheckable(True)
        self._cc_btn.setChecked(True)
        self._cc_btn.setToolTip("Toggle captions")
        self._cc_btn.toggled.connect(self._on_cc_toggled)
        row.addWidget(self._cc_btn)

        self._expand_btn = QPushButton("⤢")
        self._expand_btn.setObjectName("IconBtn")
        self._expand_btn.setToolTip("Expand to full Screen")
        self._expand_btn.clicked.connect(self.expand_requested.emit)
        row.addWidget(self._expand_btn)

        self._close_btn = QPushButton("✕")
        self._close_btn.setObjectName("IconBtn")
        self._close_btn.setToolTip("Close")
        self._close_btn.clicked.connect(self.close_requested.emit)
        row.addWidget(self._close_btn)

        outer.addWidget(self._card)
        self.adjustSize()

        # Connect controller signals
        self.controller.mode_changed.connect(self._on_mode_changed)
        self.controller.state_changed.connect(self._on_state_changed)
        self.controller.timer_updated.connect(self._timer_label.setText)
        self.controller.caption_received.connect(self._on_caption_received)
        self.controller.status_message.connect(self._on_status_message)

    def place_default(self) -> None:
        """Position neatly near the top-center of the primary screen on first launch."""
        screen = self.screen()
        if screen is not None:
            avail = screen.availableGeometry()
            x = avail.center().x() - (self.width() // 2)
            y = avail.top() + 28
            self.move(x, y)

    def show_with_captions_if_active(self) -> None:
        self.show()
        self.raise_()
        self._sync_caption_visibility()

    def hide_all(self) -> None:
        self.caption_bar.hide()
        self.hide()

    def _toggle_record(self) -> None:
        if self.controller.state == "recording":
            self.controller.stop_recording()
        elif self.controller.state in ("idle", "error"):
            self.controller.start_recording()

    def _on_cc_toggled(self, checked: bool) -> None:
        self._captions_enabled = checked
        self._sync_caption_visibility()

    def _sync_caption_visibility(self) -> None:
        should_show = (
            self.isVisible()
            and self._captions_enabled
            and self.controller.mode == CaptureMode.LIVE
            and self.controller.state in ("recording", "transcribing")
        )
        if should_show:
            self.caption_bar.anchor_to_pill(self)
            self.caption_bar.show()
        else:
            self.caption_bar.hide()

    def _on_mode_changed(self, mode: str) -> None:
        self._live_btn.setChecked(mode == CaptureMode.LIVE.value)
        self._batch_btn.setChecked(mode == CaptureMode.BATCH.value)
        self._cc_btn.setEnabled(mode == CaptureMode.LIVE.value)
        self._sync_caption_visibility()

    def _on_state_changed(self, state: str, _message: str) -> None:
        busy = state in ("recording", "transcribing")
        self._live_btn.setEnabled(not busy)
        self._batch_btn.setEnabled(not busy)

        if state == "recording":
            self._rec_btn.setObjectName("StopBtn")
            self._rec_btn.setText("■ Stop")
            self._rec_btn.setEnabled(True)
            if self.controller.mode == CaptureMode.LIVE:
                self.caption_bar.clear_captions()
        elif state == "transcribing":
            self._rec_btn.setObjectName("StopBtn")
            self._rec_btn.setText("Working...")
            self._rec_btn.setEnabled(False)
        else:
            self._rec_btn.setObjectName("RecordBtn")
            self._rec_btn.setText("● Rec")
            self._rec_btn.setEnabled(True)

        self._rec_btn.style().unpolish(self._rec_btn)
        self._rec_btn.style().polish(self._rec_btn)
        self._sync_caption_visibility()

    def _on_caption_received(self, _formatted_line: str, plain_text: str) -> None:
        if self.controller.mode == CaptureMode.LIVE:
            self.caption_bar.push_caption(plain_text)
            self._sync_caption_visibility()

    def _on_status_message(self, message: str) -> None:
        self.setToolTip(message)
        if self.controller.state == "error":
            self.caption_bar.push_caption(f"Error: {message}")
            if self.isVisible():
                self.caption_bar.anchor_to_pill(self)
                self.caption_bar.show()
        elif (
            self.controller.mode == CaptureMode.LIVE
            and self.controller.state == "recording"
        ):
            self.caption_bar.set_status_text(message)
            if self._captions_enabled and self.isVisible():
                self.caption_bar.anchor_to_pill(self)
                self.caption_bar.show()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag_offset is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self.move(event.globalPosition().toPoint() - self._drag_offset)
            if self.caption_bar.isVisible():
                self.caption_bar.anchor_to_pill(self)
            event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._drag_offset = None
        event.accept()

    def closeEvent(self, event: QCloseEvent) -> None:
        self.caption_bar.close()
        self.close_requested.emit()
        event.accept()

