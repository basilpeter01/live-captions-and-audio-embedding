"""Live caption bar attached to the floating pill."""

from __future__ import annotations

from collections import deque

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout, QWidget


class CaptionBar(QWidget):
    """Frameless always-on-top caption strip showing the latest live lines."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setFixedWidth(540)

        self._lines: deque[str] = deque(maxlen=3)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)

        self._card = QFrame()
        self._card.setObjectName("CaptionCard")
        card_layout = QVBoxLayout(self._card)
        card_layout.setContentsMargins(14, 10, 14, 10)

        self._label = QLabel("Live captions will appear here when recording...")
        self._label.setWordWrap(True)
        self._label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._label.setStyleSheet(
            "font-size: 14px; font-weight: 500; color: #f8fafc; line-height: 1.35;"
        )
        card_layout.addWidget(self._label)
        root.addWidget(self._card)

    def clear_captions(self) -> None:
        self._lines.clear()
        self._label.setText("Listening for speech...")
        self.adjustSize()

    def set_status_text(self, text: str) -> None:
        """Display a transient loading/status line when no captions have arrived yet."""
        if not self._lines and text.strip():
            self._label.setText(text.strip())
            self.adjustSize()

    def push_caption(self, text: str) -> None:
        cleaned = text.strip()
        if not cleaned:
            return
        self._lines.append(cleaned)
        self._label.setText("\n".join(self._lines))
        self.adjustSize()

    def anchor_to_pill(self, pill: QWidget) -> None:
        """Position cleanly centered below (or above if near bottom edge) the floating pill."""
        pill_geo = pill.frameGeometry()
        screen = pill.screen()
        avail = screen.availableGeometry() if screen else None

        x = pill_geo.center().x() - (self.width() // 2)
        y = pill_geo.bottom() + 8
        if avail is not None:
            x = max(avail.left() + 8, min(x, avail.right() - self.width() - 8))
            if y + self.height() > avail.bottom() - 8:
                y = max(avail.top() + 8, pill_geo.top() - self.height() - 8)
        self.move(x, y)

