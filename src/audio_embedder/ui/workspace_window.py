"""Full-size / full-screen workspace showing speech-to-text & scaffolded RAG utilities."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QCloseEvent, QDesktopServices
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from audio_embedder.audio.capture import AudioSink
from audio_embedder.config import CaptureMode
from audio_embedder.controller import SessionController
from audio_embedder.rag.store import IndexStatus, IndexSummary, SearchResult


class WorkspaceWindow(QMainWindow):
    """Expanded full-screen-capable dashboard with Speech-to-Text + LanceDB search."""

    collapse_requested = Signal()
    close_requested = Signal()

    def __init__(self, controller: SessionController, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.controller = controller
        self._allow_close = False

        self.setWindowTitle("Audio & RAG Workspace")
        self.resize(1240, 780)

        root = QWidget()
        root.setObjectName("WorkspaceRoot")
        self.setCentralWidget(root)

        main_layout = QVBoxLayout(root)
        main_layout.setContentsMargins(18, 16, 18, 14)
        main_layout.setSpacing(14)

        main_layout.addWidget(self._build_header())
        main_layout.addWidget(self._build_body(), stretch=1)
        main_layout.addWidget(self._build_footer())

        # Wire signals
        self.controller.mode_changed.connect(self._on_mode_changed)
        self.controller.state_changed.connect(self._on_state_changed)
        self.controller.vram_status_changed.connect(self._on_vram_status)
        self.controller.timer_updated.connect(self._timer_lbl.setText)
        self.controller.level_updated.connect(self._on_level)
        self.controller.caption_received.connect(self._on_caption_received)
        self.controller.transcript_loaded.connect(self._on_transcript_loaded)
        self.controller.library_updated.connect(self.refresh_library)
        self.controller.sinks_updated.connect(self._on_sinks_updated)
        self.controller.status_message.connect(self._status_lbl.setText)
        self.controller.index_status_updated.connect(self._on_index_status_updated)
        self.controller.index_finished.connect(self._on_index_finished)
        self.controller.index_failed.connect(self._on_index_failed)
        self.controller.search_finished.connect(self._on_search_finished)
        self.controller.search_failed.connect(self._on_search_failed)

        self.refresh_library()
        self.controller.refresh_sinks()

    def _build_header(self) -> QWidget:
        bar = QFrame()
        bar.setObjectName("PanelCard")
        row = QHBoxLayout(bar)
        row.setContentsMargins(14, 10, 14, 10)
        row.setSpacing(10)

        title = QLabel("Audio & RAG Workspace")
        title.setStyleSheet("font-size: 17px; font-weight: 700; color: #f0f6fc;")
        row.addWidget(title)

        subtitle = QLabel("X11 • PipeWire • faster-whisper")
        subtitle.setObjectName("MutedLabel")
        row.addWidget(subtitle)

        self._vram_badge = QLabel("Whisper GPU: Idle (0 MB)")
        self._vram_badge.setObjectName("VramBadgeIdle")
        row.addWidget(self._vram_badge)

        row.addStretch(1)

        self._fullscreen_btn = QPushButton("⛶ Full Screen")
        self._fullscreen_btn.setObjectName("FullScreenBtn")
        self._fullscreen_btn.setCheckable(True)
        self._fullscreen_btn.toggled.connect(self._toggle_fullscreen)

        self._collapse_btn = QPushButton("⤡ Floating Window")
        self._collapse_btn.setObjectName("FloatingBtn")
        self._collapse_btn.clicked.connect(self.collapse_requested.emit)

        btn_w = max(
            self._fullscreen_btn.sizeHint().width(),
            self._collapse_btn.sizeHint().width(),
            152,
        )
        self._fullscreen_btn.setFixedWidth(btn_w)
        self._collapse_btn.setFixedWidth(btn_w)

        row.addWidget(self._fullscreen_btn)
        row.addWidget(self._collapse_btn)

        exit_btn = QPushButton("✕ Quit")
        exit_btn.setObjectName("QuitBtn")
        exit_btn.clicked.connect(self.close_requested.emit)
        row.addWidget(exit_btn)

        return bar

    def _build_body(self) -> QWidget:
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)

        left_col = QWidget()
        left_layout = QVBoxLayout(left_col)
        left_layout.setContentsMargins(0, 0, 8, 0)
        left_layout.setSpacing(12)
        left_layout.addWidget(self._build_capture_card())
        left_layout.addWidget(self._build_transcript_and_library_card(), stretch=1)

        right_col = QWidget()
        right_layout = QVBoxLayout(right_col)
        right_layout.setContentsMargins(8, 0, 0, 0)
        right_layout.setSpacing(12)
        right_layout.addWidget(self._build_indexing_stub_card())
        right_layout.addWidget(self._build_rag_stub_card(), stretch=1)

        splitter.addWidget(left_col)
        splitter.addWidget(right_col)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        return splitter

    def _build_capture_card(self) -> QWidget:
        card = QFrame()
        card.setObjectName("PanelCard")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(10)

        top = QHBoxLayout()
        hdr = QLabel("Speech-to-Text Capture")
        hdr.setObjectName("SectionTitle")
        top.addWidget(hdr)
        top.addStretch(1)

        self._live_btn = QPushButton("Live Mode")
        self._live_btn.setObjectName("ModeBtn")
        self._live_btn.setCheckable(True)
        self._live_btn.setChecked(True)
        self._live_btn.clicked.connect(lambda: self.controller.set_mode(CaptureMode.LIVE))

        self._batch_btn = QPushButton("Batch Mode")
        self._batch_btn.setObjectName("ModeBtn")
        self._batch_btn.setCheckable(True)
        self._batch_btn.clicked.connect(lambda: self.controller.set_mode(CaptureMode.BATCH))

        self._mode_group = QButtonGroup(self)
        self._mode_group.setExclusive(True)
        self._mode_group.addButton(self._live_btn)
        self._mode_group.addButton(self._batch_btn)
        top.addWidget(self._live_btn)
        top.addWidget(self._batch_btn)
        layout.addLayout(top)

        # Row: recording name & batch model selector
        form_row = QHBoxLayout()
        form_row.setSpacing(10)

        name_col = QVBoxLayout()
        name_lbl = QLabel("Recording Name")
        name_lbl.setObjectName("MutedLabel")
        self._name_input = QLineEdit()
        self._name_input.setPlaceholderText("Name the recording, leave blank for (YYYY-MM-DD_HH-MM-SS)")
        self._name_input.textChanged.connect(self.controller.set_recording_name)
        name_col.addWidget(name_lbl)
        name_col.addWidget(self._name_input)
        form_row.addLayout(name_col, stretch=2)

        model_col = QVBoxLayout()
        model_lbl = QLabel("Batch Whisper Model:")
        model_lbl.setObjectName("MutedLabel")
        self._batch_model_combo = QComboBox()
        self._batch_model_combo.addItem("distil-medium.en (Default • ~1.3–1.8 GB)", "distil-medium.en")
        self._batch_model_combo.addItem("distil-large-v3 (Higher Accuracy • ~1.8–2.2 GB)", "distil-large-v3")
        self._batch_model_combo.currentIndexChanged.connect(self._on_batch_model_changed)
        model_col.addWidget(model_lbl)
        model_col.addWidget(self._batch_model_combo)
        form_row.addLayout(model_col, stretch=1)
        layout.addLayout(form_row)

        # Row: PipeWire sink + Record/Stop + Timer + Audio Level
        ctrl_row = QHBoxLayout()
        ctrl_row.setSpacing(10)

        self._sink_combo = QComboBox()
        self._sink_combo.currentIndexChanged.connect(self._on_sink_changed)
        ctrl_row.addWidget(self._sink_combo, stretch=2)

        refresh_sinks_btn = QPushButton("↻ Sinks")
        refresh_sinks_btn.clicked.connect(self.controller.refresh_sinks)
        ctrl_row.addWidget(refresh_sinks_btn)

        self._rec_btn = QPushButton("● Start Recording")
        self._rec_btn.setObjectName("RecordBtn")
        self._rec_btn.clicked.connect(self._toggle_record)
        ctrl_row.addWidget(self._rec_btn)

        self._timer_lbl = QLabel("00:00:00")
        self._timer_lbl.setStyleSheet("font-family: monospace; font-size: 14px; font-weight: 600;")
        ctrl_row.addWidget(self._timer_lbl)
        layout.addLayout(ctrl_row)

        self._level_bar = QProgressBar()
        self._level_bar.setRange(0, 100)
        self._level_bar.setValue(0)
        self._level_bar.setTextVisible(False)
        layout.addWidget(self._level_bar)

        return card

    def _build_transcript_and_library_card(self) -> QWidget:
        card = QFrame()
        card.setObjectName("PanelCard")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(10)

        header = QHBoxLayout()
        self._preview_title = QLabel("Transcript Viewer")
        self._preview_title.setObjectName("SectionTitle")
        header.addWidget(self._preview_title)
        header.addStretch(1)

        open_rec_btn = QPushButton("Open recordings")
        open_rec_btn.clicked.connect(lambda: self._open_dir(self.controller.config.recordings_dir))
        header.addWidget(open_rec_btn)

        open_txt_btn = QPushButton("Open transcripts")
        open_txt_btn.clicked.connect(lambda: self._open_dir(self.controller.config.transcripts_dir))
        header.addWidget(open_txt_btn)
        layout.addLayout(header)

        content_split = QSplitter(Qt.Orientation.Horizontal)

        tabs = QTabWidget()
        # Transcripts tab
        txt_tab = QWidget()
        txt_layout = QVBoxLayout(txt_tab)
        txt_layout.setContentsMargins(4, 6, 4, 4)
        self._txt_list = QListWidget()
        self._txt_list.itemClicked.connect(self._on_transcript_item_clicked)
        txt_layout.addWidget(self._txt_list)
        tabs.addTab(txt_tab, "Transcripts (.txt)")

        # Recordings tab
        wav_tab = QWidget()
        wav_layout = QVBoxLayout(wav_tab)
        wav_layout.setContentsMargins(4, 6, 4, 4)
        self._wav_list = QListWidget()
        wav_layout.addWidget(self._wav_list)
        self._retranscribe_btn = QPushButton("Transcribe Selected .wav file")
        self._retranscribe_btn.setObjectName("PrimaryBtn")
        self._retranscribe_btn.clicked.connect(self._transcribe_selected_wav)
        wav_layout.addWidget(self._retranscribe_btn)
        tabs.addTab(wav_tab, "Recordings (.wav)")

        self._transcript_view = QPlainTextEdit()
        self._transcript_view.setReadOnly(True)
        self._transcript_view.setPlaceholderText(
            "Timestamped transcript output will appear here after transcription..."
        )

        content_split.addWidget(tabs)
        content_split.addWidget(self._transcript_view)
        content_split.setStretchFactor(0, 1)
        content_split.setStretchFactor(1, 2)
        layout.addWidget(content_split, stretch=1)

        return card

    def _build_indexing_stub_card(self) -> QWidget:
        card = QFrame()
        card.setObjectName("PanelCard")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(8)

        hdr = QLabel("Knowledge Indexing (embeddings)")
        hdr.setObjectName("SectionTitle")
        layout.addWidget(hdr)

        info = QLabel(
            "Embedding model (BAAI/bge-small-en-v1.5)\n"
        )
        info.setObjectName("MutedLabel")
        info.setWordWrap(True)
        layout.addWidget(info)

        row = QHBoxLayout()
        self._embeds_status_lbl = QLabel("Status: Checking...")
        self._embeds_status_lbl.setObjectName("MutedLabel")
        self._embeds_status_lbl.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        row.addWidget(self._embeds_status_lbl, stretch=1)

        self._index_btn_label = "Index Transcripts"
        self._index_btn = QPushButton(self._index_btn_label)
        self._index_btn.setObjectName("PrimaryBtn")
        self._index_btn.setMinimumWidth(self._index_btn.sizeHint().width() + 8)
        self._index_btn.clicked.connect(self._on_index_clicked)
        row.addWidget(self._index_btn)
        layout.addLayout(row)

        self._open_embeds_btn = QPushButton("Open embeddings")
        self._open_embeds_btn.setEnabled(False)
        self._open_embeds_btn.clicked.connect(lambda: self._open_dir(self.controller.config.embeds_dir))
        row.addWidget(self._open_embeds_btn)

        return card

    def _build_rag_stub_card(self) -> QWidget:
        card = QFrame()
        card.setObjectName("PanelCard")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(8)

        hdr_row = QHBoxLayout()
        hdr = QLabel("Search VectorDB")
        hdr.setObjectName("SectionTitle")
        hdr_row.addWidget(hdr)
        hdr_row.addStretch(1)

        self._copy_results_btn = QPushButton("Copy Results")
        self._copy_results_btn.setEnabled(False)
        self._copy_results_btn.clicked.connect(self._copy_search_results)
        hdr_row.addWidget(self._copy_results_btn)
        layout.addLayout(hdr_row)

        hint = QLabel(
            "Semantic Search on the DB"
        )
        hint.setObjectName("MutedLabel")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        ask_row = QHBoxLayout()
        self._question_input = QLineEdit()
        self._question_input.setPlaceholderText("Search here...")
        self._question_input.returnPressed.connect(self._on_search_clicked)
        ask_row.addWidget(self._question_input, stretch=1)

        self._topk_combo = QComboBox()
        self._topk_combo.addItem("Top 3", 3)
        self._topk_combo.addItem("Top 5", 5)
        self._topk_combo.addItem("Top 10", 10)
        self._topk_combo.setCurrentIndex(1)
        ask_row.addWidget(self._topk_combo)

        self._ask_btn = QPushButton("Search")
        self._ask_btn.setObjectName("PrimaryBtn")
        self._ask_btn.setMinimumWidth(self._ask_btn.sizeHint().width() + 8)
        self._ask_btn.clicked.connect(self._on_search_clicked)
        ask_row.addWidget(self._ask_btn)
        layout.addLayout(ask_row)

        self._answer_view = QPlainTextEdit()
        self._answer_view.setReadOnly(True)
        self._answer_view.setPlaceholderText(
            "Search results will be shown here..."
        )
        layout.addWidget(self._answer_view, stretch=1)

        return card

    def _build_footer(self) -> QWidget:
        row = QHBoxLayout()
        self._status_lbl = QLabel("Ready — choose mode and click Start Recording.")
        self._status_lbl.setObjectName("MutedLabel")
        self._status_lbl.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        row.addWidget(self._status_lbl, stretch=1)

        cwd_lbl = QLabel(f"Workspace: {self.controller.config.cwd}")
        cwd_lbl.setObjectName("MutedLabel")
        row.addWidget(cwd_lbl)

        wrap = QWidget()
        wrap.setLayout(row)
        return wrap

    def _toggle_fullscreen(self, checked: bool) -> None:
        if checked:
            self.showFullScreen()
            self._fullscreen_btn.setText("❐ Windowed")
        else:
            self.showMaximized()
            self._fullscreen_btn.setText("⛶ Full Screen")

    def _toggle_record(self) -> None:
        if self.controller.state == "recording":
            self.controller.stop_recording()
        elif self.controller.state in ("idle", "error"):
            self.controller.start_recording()

    def _on_mode_changed(self, mode: str) -> None:
        self._live_btn.setChecked(mode == CaptureMode.LIVE.value)
        self._batch_btn.setChecked(mode == CaptureMode.BATCH.value)

    def _on_batch_model_changed(self) -> None:
        model = self._batch_model_combo.currentData()
        if model:
            self.controller.set_batch_model(str(model))

    def _on_sink_changed(self) -> None:
        target = self._sink_combo.currentData()
        self.controller.set_sink_target(str(target) if target else None)

    def _on_sinks_updated(self, sinks: list[AudioSink]) -> None:
        current = self._sink_combo.currentData()
        self._sink_combo.blockSignals(True)
        self._sink_combo.clear()
        for sink in sinks:
            self._sink_combo.addItem(sink.label, sink.target)
        if current is not None:
            idx = self._sink_combo.findData(current)
            if idx >= 0:
                self._sink_combo.setCurrentIndex(idx)
        self._sink_combo.blockSignals(False)

    def _on_state_changed(self, state: str, _message: str) -> None:
        busy = state in ("recording", "transcribing")
        self._live_btn.setEnabled(not busy)
        self._batch_btn.setEnabled(not busy)
        self._name_input.setEnabled(not busy)
        self._batch_model_combo.setEnabled(not busy)
        self._sink_combo.setEnabled(not busy)
        self._retranscribe_btn.setEnabled(not busy)

        if state == "recording":
            self._rec_btn.setObjectName("StopBtn")
            self._rec_btn.setText("■ Stop Recording")
            self._rec_btn.setEnabled(True)
        elif state == "transcribing":
            self._rec_btn.setObjectName("StopBtn")
            self._rec_btn.setText("Transcribing...")
            self._rec_btn.setEnabled(False)
        else:
            self._rec_btn.setObjectName("RecordBtn")
            self._rec_btn.setText("● Start Recording")
            self._rec_btn.setEnabled(True)

        self._rec_btn.style().unpolish(self._rec_btn)
        self._rec_btn.style().polish(self._rec_btn)

    def _on_vram_status(self, text: str, active: bool) -> None:
        self._vram_badge.setText(text)
        self._vram_badge.setObjectName("VramBadgeActive" if active else "VramBadgeIdle")
        self._vram_badge.style().unpolish(self._vram_badge)
        self._vram_badge.style().polish(self._vram_badge)

    def _on_level(self, level: float) -> None:
        self._level_bar.setValue(int(max(0.0, min(1.0, level)) * 100))

    def _on_caption_received(self, formatted_line: str, _plain: str) -> None:
        self._transcript_view.appendPlainText(formatted_line)

    def _on_transcript_loaded(self, filename: str, text: str) -> None:
        self._preview_title.setText(f"Transcript Viewer — {filename}")
        self._transcript_view.setPlainText(text)

    def refresh_library(self) -> None:
        cfg = self.controller.config
        self._txt_list.clear()
        if cfg.transcripts_dir.is_dir():
            for path in sorted(cfg.transcripts_dir.glob("*.txt"), reverse=True):
                item = QListWidgetItem(path.name)
                item.setData(Qt.ItemDataRole.UserRole, str(path))
                self._txt_list.addItem(item)

        self._wav_list.clear()
        if cfg.recordings_dir.is_dir():
            for path in sorted(cfg.recordings_dir.glob("*.wav"), reverse=True):
                size_mb = path.stat().st_size / (1024 * 1024)
                item = QListWidgetItem(f"{path.name} ({size_mb:.1f} MB)")
                item.setData(Qt.ItemDataRole.UserRole, str(path))
                self._wav_list.addItem(item)

        self.controller.refresh_index_status()

    def _on_transcript_item_clicked(self, item: QListWidgetItem) -> None:
        path = Path(item.data(Qt.ItemDataRole.UserRole))
        if path.exists():
            self._preview_title.setText(f"Transcript Viewer — {path.name}")
            self._transcript_view.setPlainText(path.read_text(encoding="utf-8"))

    def _transcribe_selected_wav(self) -> None:
        item = self._wav_list.currentItem()
        if item is None:
            self._status_lbl.setText("Select a .wav recording from recordings first.")
            return
        wav_path = Path(item.data(Qt.ItemDataRole.UserRole))
        self.controller.start_batch_transcription(wav_path)

    def _open_dir(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def _on_index_clicked(self) -> None:
        self._index_btn.setEnabled(False)
        self._index_btn.setText("Indexing...")
        self._embeds_status_lbl.setText("Indexing transcripts...")
        self.controller.start_indexing()

    def _on_index_status_updated(self, status: IndexStatus) -> None:
        self._open_embeds_btn.setEnabled(status.db_exists)
        if not status.db_exists:
            self._embeds_status_lbl.setText(
                f"Not indexed yet • {status.total_files} transcript(s) ready"
            )
            return
        parts = [f"Indexed {status.indexed_files}/{status.total_files} file(s) ({status.total_chunks} chunks)"]
        if status.pending_files:
            parts.append(f"{status.pending_files} pending")
        if status.removed_files:
            parts.append(f"{status.removed_files} deleted")
        self._embeds_status_lbl.setText(" • ".join(parts))

    def _on_index_finished(self, summary: IndexSummary) -> None:
        self._index_btn.setEnabled(True)
        self._index_btn.setText(self._index_btn_label)

    def _on_index_failed(self, message: str) -> None:
        self._index_btn.setEnabled(True)
        self._index_btn.setText(self._index_btn_label)
        self._embeds_status_lbl.setText(f"Index error: {message}")

    def _on_search_clicked(self) -> None:
        query = self._question_input.text().strip()
        if not query:
            self._status_lbl.setText("Enter a search topic or question first.")
            return
        self._ask_btn.setEnabled(False)
        self._ask_btn.setText("Searching...")
        top_k = int(self._topk_combo.currentData() or 5)
        self.controller.start_search(query, top_k=top_k)

    def _on_search_finished(self, query: str, results: list[SearchResult]) -> None:
        self._ask_btn.setEnabled(True)
        self._ask_btn.setText("Search")
        if not results:
            self._copy_results_btn.setEnabled(False)
            self._answer_view.setPlainText(
                f"Nothing matched for: '{query}'.\n"
            )
            return

        blocks: list[str] = []
        for idx, res in enumerate(results, start=1):
            header = (
                f"#{idx}  [{res.source_file} @ {res.start_timestamp} – {res.end_timestamp}]"
                f"  (score: {res.score:.2f})"
            )
            blocks.append(f"{header}\n{res.text}")
        self._answer_view.setPlainText(("\n" + ("-" * 60) + "\n").join(blocks))
        self._copy_results_btn.setEnabled(True)

    def _on_search_failed(self, message: str) -> None:
        self._ask_btn.setEnabled(True)
        self._ask_btn.setText("Search")
        self._copy_results_btn.setEnabled(False)
        self._answer_view.setPlainText(f"Search error: {message}")

    def _copy_search_results(self) -> None:
        text = self._answer_view.toPlainText().strip()
        if text:
            QApplication.clipboard().setText(text)
            self._status_lbl.setText("Copied results to clipboard.")

    def allow_close_and_close(self) -> None:
        self._allow_close = True
        self.close()

    def closeEvent(self, event: QCloseEvent) -> None:
        if not self._allow_close:
            # Clicking window X cleanly exits via close_requested (unloading VRAM).
            event.ignore()
            self.close_requested.emit()
            return
        event.accept()

