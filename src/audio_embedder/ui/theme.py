"""Shared dark theme styles for floating pill and full workspace window."""

APP_STYLESHEET = """
QWidget {
    font-family: "Inter", "Ubuntu", "Segoe UI", sans-serif;
    color: #e6edf3;
}

QMainWindow, QWidget#WorkspaceRoot {
    background-color: #0d1117;
}

QFrame#FloatingPillCard {
    background-color: rgba(20, 24, 33, 242);
    border: 1px solid #30363d;
    border-radius: 22px;
}

QFrame#CaptionCard {
    background-color: rgba(12, 14, 20, 215);
    border: 1px solid rgba(255, 255, 255, 35);
    border-radius: 12px;
}

QFrame#PanelCard {
    background-color: #161b22;
    border: 1px solid #2b313a;
    border-radius: 12px;
}

QLabel#SectionTitle {
    font-size: 14px;
    font-weight: 600;
    color: #f0f6fc;
}

QLabel#MutedLabel {
    color: #8b949e;
    font-size: 12px;
}

QLabel#VramBadgeIdle {
    background-color: rgba(46, 160, 67, 26);
    border: none;
    border-radius: 6px;
    padding: 4px 10px;
    color: #7ee787;
    font-size: 12px;
    font-weight: 500;
}

QLabel#VramBadgeActive {
    background-color: rgba(210, 153, 34, 30);
    border: none;
    border-radius: 6px;
    padding: 4px 10px;
    color: #f2cc60;
    font-size: 12px;
    font-weight: 500;
}

QLineEdit, QComboBox, QTextEdit, QPlainTextEdit, QListWidget {
    background-color: #0d1117;
    border: 1px solid #30363d;
    border-radius: 8px;
    padding: 6px 10px;
    color: #e6edf3;
    selection-background-color: #1f6feb;
}

QLineEdit:focus, QComboBox:focus, QTextEdit:focus, QPlainTextEdit:focus {
    border-color: #58a6ff;
}

QPushButton {
    background-color: #21262d;
    border: 1px solid #30363d;
    border-radius: 8px;
    padding: 6px 12px;
    font-weight: 500;
}

QPushButton:hover {
    background-color: #30363d;
}

QPushButton:disabled {
    color: #6e7681;
    background-color: #161b22;
}

QPushButton#PrimaryBtn {
    background-color: #1f6feb;
    border-color: #388bfd;
    color: #ffffff;
}

QPushButton#PrimaryBtn:hover {
    background-color: #388bfd;
}

QPushButton#FullScreenBtn {
    background-color: rgba(56, 139, 253, 24);
    border-color: #2f6feb;
    color: #79c0ff;
}

QPushButton#FullScreenBtn:hover {
    background-color: rgba(56, 139, 253, 45);
    border-color: #58a6ff;
    color: #cae8ff;
}

QPushButton#FullScreenBtn:checked {
    background-color: rgba(56, 139, 253, 72);
    border-color: #79c0ff;
    color: #ffffff;
}

QPushButton#FloatingBtn {
    background-color: rgba(56, 139, 253, 24);
    border-color: #2f6feb;
    color: #79c0ff;
}

QPushButton#FloatingBtn:hover {
    background-color: rgba(56, 139, 253, 45);
    border-color: #58a6ff;
    color: #cae8ff;
}

QPushButton#QuitBtn {
    background-color: rgba(248, 81, 73, 24);
    border-color: #da3633;
    color: #ffa198;
}

QPushButton#QuitBtn:hover {
    background-color: rgba(248, 81, 73, 48);
    border-color: #f85149;
    color: #ffffff;
}

QPushButton#RecordBtn {
    background-color: #da3633;
    border-color: #f85149;
    color: #ffffff;
    font-weight: 600;
    border-radius: 14px;
    padding: 5px 14px;
}

QPushButton#RecordBtn:hover {
    background-color: #f85149;
}

QPushButton#StopBtn {
    background-color: #b62324;
    border-color: #ff7b72;
    color: #ffffff;
    font-weight: 600;
    border-radius: 14px;
    padding: 5px 14px;
}

QPushButton#ModeBtn {
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 11px;
    padding: 4px 10px;
    color: #8b949e;
    font-size: 12px;
    font-weight: 600;
}

QPushButton#ModeBtn:checked {
    background-color: #1f6feb;
    border-color: #388bfd;
    color: #ffffff;
}

QPushButton#IconBtn {
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 12px;
    padding: 4px 7px;
    color: #c9d1d9;
}

QPushButton#IconBtn:hover {
    background-color: rgba(255, 255, 255, 24);
}

QPushButton#IconBtn:checked {
    background-color: rgba(88, 166, 255, 50);
    color: #79c0ff;
}

QProgressBar {
    background-color: #0d1117;
    border: 1px solid #30363d;
    border-radius: 4px;
    height: 8px;
    text-align: center;
}

QProgressBar::chunk {
    background-color: #3fb950;
    border-radius: 3px;
}
"""

