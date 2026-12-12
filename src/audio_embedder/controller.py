"""Shared Qt controller coordinating capture, isolated Whisper worker, and UI views."""

from __future__ import annotations

import threading
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QObject, QThread, QTimer, Signal

from audio_embedder.audio.capture import AudioSink, PipeWireCapture, list_audio_sinks
from audio_embedder.audio.vad import LiveChunker
from audio_embedder.config import (
    AppConfig,
    CaptureMode,
    sanitize_recording_name,
    unique_base_name,
)
from audio_embedder.rag.store import IndexStatus, IndexSummary, SearchResult, VectorStore
from audio_embedder.transcribe.worker import WhisperProcessHandle
from audio_embedder.transcribe.writer import TranscriptWriter, format_timestamp


class _IndexWorkerThread(QThread):
    progress = Signal(str)
    completed = Signal(object)
    failed = Signal(str)

    def __init__(self, store: VectorStore, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.store = store

    def run(self) -> None:
        try:
            summary = self.store.index_transcripts(on_progress=self.progress.emit)
            self.completed.emit(summary)
        except Exception as exc:
            self.failed.emit(str(exc))


class _SearchWorkerThread(QThread):
    completed = Signal(str, list)
    failed = Signal(str)

    def __init__(
        self,
        store: VectorStore,
        query: str,
        top_k: int,
        min_score: float,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.store = store
        self.query = query
        self.top_k = top_k
        self.min_score = min_score

    def run(self) -> None:
        try:
            results = self.store.search(
                self.query, top_k=self.top_k, min_score=self.min_score
            )
            self.completed.emit(self.query, results)
        except Exception as exc:
            self.failed.emit(str(exc))


class SessionController(QObject):
    """Coordinates audio recording, live/batch Whisper transcription, and VRAM lifecycle."""

    state_changed = Signal(str, str)  # state ("idle"|"recording"|"transcribing"|"error"), message
    mode_changed = Signal(str)  # "live" | "batch"
    vram_status_changed = Signal(str, bool)  # display label, active_on_gpu
    timer_updated = Signal(str)  # HH:MM:SS
    level_updated = Signal(float)  # 0.0 .. 1.0
    caption_received = Signal(str, str)  # formatted line "[HH:MM:SS] ...", plain text
    transcript_loaded = Signal(str, str)  # filename, full text
    library_updated = Signal()
    sinks_updated = Signal(list)  # list[AudioSink]
    status_message = Signal(str)
    index_status_updated = Signal(object)  # IndexStatus
    index_finished = Signal(object)  # IndexSummary
    index_failed = Signal(str)
    search_finished = Signal(str, list)  # query, list[SearchResult]
    search_failed = Signal(str)

    def __init__(self, config: AppConfig | None = None, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.config = config or AppConfig()
        self.vector_store = VectorStore(
            transcripts_dir=self.config.transcripts_dir,
            embeds_dir=self.config.embeds_dir,
            model_name=self.config.embedding_model,
            cache_dir=self.config.embedding_cache_dir,
            max_chars=self.config.rag_chunk_max_chars,
            overlap_lines=self.config.rag_chunk_overlap_lines,
        )
        self.mode: CaptureMode = CaptureMode.LIVE
        self.recording_name: str = ""
        self.selected_sink: str | None = None
        self.state: str = "idle"

        self._capture: PipeWireCapture | None = None
        self._chunker: LiveChunker | None = None
        self._worker = WhisperProcessHandle()
        self._writer: TranscriptWriter | None = None
        self._current_wav: Path | None = None
        self._current_txt: Path | None = None
        self._final_duration_sec: float = 0.0
        self._draining_live: bool = False
        self._pcm_lock = threading.Lock()
        self._latest_rms = 0.0
        self._index_thread: _IndexWorkerThread | None = None
        self._search_thread: _SearchWorkerThread | None = None

        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(120)
        self._poll_timer.timeout.connect(self._on_tick)

    @property
    def is_busy(self) -> bool:
        return self.state in ("recording", "transcribing")

    def refresh_sinks(self) -> None:
        sinks: list[AudioSink] = list_audio_sinks()
        self.sinks_updated.emit(sinks)

    def refresh_index_status(self) -> IndexStatus:
        status = self.vector_store.get_status()
        self.index_status_updated.emit(status)
        return status

    def start_indexing(self) -> None:
        if self._index_thread is not None and self._index_thread.isRunning():
            return
        self.status_message.emit("Starting manual CPU indexing into ./embeds/lancedb...")
        thread = _IndexWorkerThread(self.vector_store, self)
        thread.progress.connect(self.status_message.emit)
        thread.completed.connect(self._on_index_completed)
        thread.failed.connect(self._on_index_failed)
        thread.finished.connect(thread.deleteLater)
        self._index_thread = thread
        thread.start()

    def _on_index_completed(self, summary: IndexSummary) -> None:
        self._index_thread = None
        self.refresh_index_status()
        self.index_finished.emit(summary)
        self.status_message.emit(
            f"Indexed {summary.indexed_files} file(s) (+{summary.added_chunks} chunks, "
            f"{summary.total_chunks} total in ./embeds/lancedb)."
        )

    def _on_index_failed(self, message: str) -> None:
        self._index_thread = None
        self.index_failed.emit(message)
        self.status_message.emit(f"Indexing failed: {message}")

    def start_search(self, query: str, top_k: int = 5) -> None:
        cleaned = query.strip()
        if not cleaned:
            self.search_failed.emit("Enter a search query first.")
            return
        if self._search_thread is not None and self._search_thread.isRunning():
            return
        self.status_message.emit(f"Searching ./embeds/lancedb for '{cleaned}'...")
        thread = _SearchWorkerThread(
            self.vector_store, cleaned, top_k, self.config.rag_min_score, self
        )
        thread.completed.connect(self._on_search_completed)
        thread.failed.connect(self._on_search_failed)
        thread.finished.connect(thread.deleteLater)
        self._search_thread = thread
        thread.start()

    def _on_search_completed(self, query: str, results: list[SearchResult]) -> None:
        self._search_thread = None
        self.search_finished.emit(query, results)
        self.status_message.emit(f"Found {len(results)} matching chunk(s) in ./embeds/lancedb.")

    def _on_search_failed(self, message: str) -> None:
        self._search_thread = None
        self.search_failed.emit(message)
        self.status_message.emit(f"Search failed: {message}")

    def set_mode(self, mode: CaptureMode) -> None:
        if self.is_busy:
            self.status_message.emit("Stop current recording/transcription before switching mode.")
            return
        if self.mode != mode:
            self.mode = mode
            self.mode_changed.emit(mode.value)

    def set_batch_model(self, model_name: str) -> None:
        if not self.is_busy:
            self.config.batch_model = model_name

    def set_recording_name(self, name: str) -> None:
        self.recording_name = name

    def set_sink_target(self, target: str | None) -> None:
        self.selected_sink = target

    def start_recording(self) -> None:
        if self.is_busy:
            return

        self.config.ensure_capture_dirs()
        now = datetime.now()
        raw_base = sanitize_recording_name(self.recording_name, now=now)
        base_name = unique_base_name(
            raw_base,
            self.config.recordings_dir,
            self.config.transcripts_dir,
        )

        self._current_wav = self.config.recordings_dir / f"{base_name}.wav"
        self._current_txt = self.config.transcripts_dir / f"{base_name}.txt"
        self._final_duration_sec = 0.0
        self._draining_live = False
        self._latest_rms = 0.0

        model_name = (
            self.config.live_model if self.mode == CaptureMode.LIVE else self.config.batch_model
        )

        if self.mode == CaptureMode.LIVE:
            self._chunker = LiveChunker(
                sample_rate=self.config.sample_rate,
                min_chunk_sec=self.config.live_min_chunk_sec,
                max_chunk_sec=self.config.live_max_chunk_sec,
                silence_sec=self.config.live_silence_sec,
                silence_rms=self.config.live_silence_rms,
            )
            self._writer = TranscriptWriter(
                path=self._current_txt,
                title=base_name,
                mode="Live",
                model_name=model_name,
                audio_filename=self._current_wav.name,
                created_at=now,
            )
            self._worker.start_live(
                model_name=model_name,
                device=self.config.device,
                compute_type=self.config.compute_type,
            )
            self.vram_status_changed.emit(f"Whisper GPU: {model_name} (loading)", True)
            self.transcript_loaded.emit(
                self._current_txt.name,
                self._current_txt.read_text(encoding="utf-8"),
            )
        else:
            self._chunker = None
            self._writer = None
            self.vram_status_changed.emit("Whisper GPU: Idle (0 MB VRAM)", False)

        self._capture = PipeWireCapture(
            wav_path=self._current_wav,
            sample_rate=self.config.sample_rate,
            channels=self.config.channels,
            target_sink=self.selected_sink,
            on_pcm=self._on_pcm_frame,
            on_error=self._on_capture_error,
        )

        try:
            self._capture.start()
        except Exception as exc:
            self._worker.stop()
            self._capture = None
            self._set_state("error", str(exc))
            self.vram_status_changed.emit("Whisper GPU: Idle (0 MB VRAM)", False)
            return

        self.timer_updated.emit("00:00:00")
        self._set_state(
            "recording",
            f"Recording ({self.mode.value.title()}) -> {base_name}.wav",
        )
        self._poll_timer.start()

    def stop_recording(self) -> None:
        if self.state != "recording" or self._capture is None:
            return

        duration = self._capture.stop()
        self._final_duration_sec = duration
        self._capture = None
        self.level_updated.emit(0.0)

        if self.mode == CaptureMode.LIVE:
            if self._chunker is not None:
                with self._pcm_lock:
                    tail = self._chunker.flush()
                if tail is not None:
                    self._worker.submit_chunk(tail.pcm_bytes, tail.start_sec, tail.end_sec)
            self._draining_live = True
            self._worker.finish_live_input()
            self._set_state("transcribing", "Finishing final live captions & unloading VRAM...")
        else:
            assert self._current_wav is not None
            self.start_batch_transcription(self._current_wav, duration_hint=duration)

    def start_batch_transcription(
        self, wav_path: Path, duration_hint: float = 0.0
    ) -> None:
        """Transcribe an existing .wav recording in Batch mode and free VRAM on exit."""
        if self.is_busy and self.state != "recording":
            return
        if not wav_path.exists():
            self._set_state("error", f"WAV file not found: {wav_path.name}")
            return

        self.config.ensure_capture_dirs()
        base_name = wav_path.stem
        txt_path = self.config.transcripts_dir / f"{base_name}.txt"
        if txt_path.exists() and wav_path != self._current_wav:
            unique = unique_base_name(
                f"{base_name}_retranscribed",
                self.config.recordings_dir,
                self.config.transcripts_dir,
            )
            txt_path = self.config.transcripts_dir / f"{unique}.txt"

        self._current_wav = wav_path
        self._current_txt = txt_path
        self._final_duration_sec = duration_hint
        self._draining_live = False

        model_name = self.config.batch_model
        self._writer = TranscriptWriter(
            path=txt_path,
            title=txt_path.stem,
            mode="Batch",
            model_name=model_name,
            audio_filename=wav_path.name,
        )
        self.transcript_loaded.emit(txt_path.name, txt_path.read_text(encoding="utf-8"))
        self._worker.start_batch(
            wav_path=wav_path,
            model_name=model_name,
            device=self.config.device,
            compute_type=self.config.compute_type,
        )
        self.vram_status_changed.emit(f"Whisper GPU: {model_name} (batch)", True)
        self._set_state("transcribing", f"Batch transcribing {wav_path.name}...")
        if not self._poll_timer.isActive():
            self._poll_timer.start()

    def _on_pcm_frame(self, pcm_bytes: bytes, rms: float) -> None:
        self._latest_rms = min(1.0, rms / 6000.0)
        if self.mode == CaptureMode.LIVE and self._chunker is not None:
            with self._pcm_lock:
                chunk = self._chunker.push(pcm_bytes, rms=rms)
            if chunk is not None:
                self._worker.submit_chunk(chunk.pcm_bytes, chunk.start_sec, chunk.end_sec)

    def _on_capture_error(self, message: str) -> None:
        self.status_message.emit(message)

    def _on_tick(self) -> None:
        if self.state == "recording" and self._capture is not None:
            self.timer_updated.emit(format_timestamp(self._capture.elapsed_seconds))
            self.level_updated.emit(self._latest_rms)

        events = self._worker.poll_events()
        for evt in events:
            etype = evt.get("type")
            if etype == "status":
                self.status_message.emit(str(evt.get("message", "")))
            elif etype == "ready":
                model = str(evt.get("model", ""))
                self.vram_status_changed.emit(f"Whisper GPU: {model} (loaded)", True)
                self.status_message.emit(f"Loaded {model} on GPU.")
            elif etype == "segment":
                text = str(evt.get("text", "")).strip()
                start_sec = float(evt.get("start", 0.0))
                if "duration" in evt and float(evt["duration"]) > 0:
                    self._final_duration_sec = float(evt["duration"])
                if text and self._writer is not None:
                    line = self._writer.append_segment(start_sec, text)
                    if line:
                        self.caption_received.emit(line, text)
            elif etype in ("done", "stopped"):
                if "duration" in evt and float(evt["duration"]) > 0:
                    self._final_duration_sec = float(evt["duration"])
                self._finish_transcription_session()
                return
            elif etype == "error":
                msg = str(evt.get("message", "Unknown transcription error"))
                self._finish_transcription_session(error_message=msg)
                return

        # Safety check: if batch or draining worker died unexpectedly without done/stopped
        if self.state == "transcribing" and not self._worker.is_alive and not events:
            self._finish_transcription_session()

    def _finish_transcription_session(self, error_message: str | None = None) -> None:
        self._poll_timer.stop()
        self._worker.stop()
        self._draining_live = False

        if self._writer is not None:
            self._writer.finalize(self._final_duration_sec)
            if self._current_txt is not None and self._current_txt.exists():
                self.transcript_loaded.emit(
                    self._current_txt.name,
                    self._current_txt.read_text(encoding="utf-8"),
                )
        self._writer = None
        self.vram_status_changed.emit("Whisper GPU: Idle (0 MB VRAM)", False)
        self.library_updated.emit()

        if error_message:
            self._set_state("error", error_message)
        else:
            saved_name = self._current_txt.name if self._current_txt else "transcript"
            self._set_state("idle", f"Saved {saved_name} • VRAM freed")

    def _set_state(self, state: str, message: str) -> None:
        self.state = state
        self.state_changed.emit(state, message)
        self.status_message.emit(message)

    def shutdown(self) -> None:
        """Called on app close: stop capture and terminate Whisper worker to free 100% VRAM."""
        self._poll_timer.stop()
        if self._capture is not None:
            try:
                dur = self._capture.stop()
                if self._final_duration_sec <= 0:
                    self._final_duration_sec = dur
            except Exception:
                pass
            self._capture = None

        self._worker.stop(timeout=1.5)
        for bg in (self._index_thread, self._search_thread):
            if bg is not None and bg.isRunning():
                bg.wait(2000)
        if self._writer is not None:
            try:
                self._writer.finalize(self._final_duration_sec)
            except Exception:
                pass
            self._writer = None
        self.vram_status_changed.emit("Whisper GPU: Idle (0 MB VRAM)", False)

