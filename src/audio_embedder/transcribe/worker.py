"""Subprocess-isolated faster-whisper workers so 100% of VRAM is freed on stop/close."""

from __future__ import annotations

import ctypes
import multiprocessing
import os
import queue
import wave
from pathlib import Path
from typing import Any

import numpy as np


def _preload_nvidia_libs() -> None:
    """Preload pip-installed CUDA 12 / cuDNN 9 shared libraries inside the child process."""
    lib_dirs: list[Path] = []
    for pkg_name in ("nvidia.cublas", "nvidia.cudnn"):
        try:
            mod = __import__(pkg_name, fromlist=["__path__", "__file__"])
            pkg_paths: list[str] = list(getattr(mod, "__path__", []) or [])
            if not pkg_paths and getattr(mod, "__file__", None):
                pkg_paths = [str(Path(mod.__file__).resolve().parent)]
            for p in pkg_paths:
                lib_dir = Path(p).resolve() / "lib"
                if lib_dir.is_dir():
                    lib_dirs.append(lib_dir)
        except Exception:
            continue

    if not lib_dirs:
        return

    existing = os.environ.get("LD_LIBRARY_PATH", "")
    extra = ":".join(str(d) for d in lib_dirs)
    os.environ["LD_LIBRARY_PATH"] = f"{extra}:{existing}" if existing else extra

    # Preload key libraries globally before CTranslate2 initializes CUDA/cuDNN.
    patterns = (
        "libcublasLt.so.12",
        "libcublas.so.12",
        "libcudnn.so.9",
        "libcudnn_ops.so.9",
        "libcudnn_cnn.so.9",
    )
    for pattern in patterns:
        for directory in lib_dirs:
            candidate = directory / pattern
            if candidate.exists():
                try:
                    ctypes.CDLL(str(candidate), mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass


def _load_whisper_model(model_name: str, device: str, compute_type: str):
    if device == "cuda":
        _preload_nvidia_libs()
    from faster_whisper import WhisperModel

    try:
        return WhisperModel(model_name, device=device, compute_type=compute_type)
    except Exception as exc:
        if device == "cuda":
            # Keep a graceful CPU fallback only if CUDA fails at runtime, and report it.
            raise RuntimeError(f"CUDA Whisper load failed ({exc})") from exc
        raise


def _live_worker_main(
    in_queue: multiprocessing.Queue,
    out_queue: multiprocessing.Queue,
    model_name: str,
    device: str,
    compute_type: str,
) -> None:
    """Long-lived child loop for Live Mode; exiting releases all CUDA memory."""
    try:
        out_queue.put({"type": "status", "message": f"Loading {model_name}..."})
        model = _load_whisper_model(model_name, device, compute_type)
        out_queue.put({"type": "ready", "model": model_name})
    except Exception as exc:
        out_queue.put({"type": "error", "message": str(exc)})
        return

    try:
        while True:
            item = in_queue.get()
            if item is None:
                break
            pcm_bytes, start_sec, _end_sec = item
            if not pcm_bytes:
                continue

            audio = (
                np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
            )
            segments, _info = model.transcribe(
                audio,
                language="en",
                beam_size=1,
                vad_filter=True,
                condition_on_previous_text=False,
            )
            for seg in segments:
                text = " ".join(seg.text.strip().split())
                if text:
                    out_queue.put(
                        {
                            "type": "segment",
                            "start": start_sec + float(seg.start),
                            "end": start_sec + float(seg.end),
                            "text": text,
                        }
                    )
    except Exception as exc:
        out_queue.put({"type": "error", "message": f"Live transcription error: {exc}"})
    finally:
        out_queue.put({"type": "stopped"})


def _load_wav_float32(wav_path: str) -> tuple[np.ndarray, float]:
    """Decode a PCM WAV directly with stdlib wave (avoids PyAV 19 metadata_errors bug)."""
    with wave.open(wav_path, "rb") as wf:
        channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        sample_rate = wf.getframerate()
        raw = wf.readframes(wf.getnframes())

    if sample_width != 2:
        raise ValueError(f"Unsupported WAV sample width: {sample_width * 8}-bit")

    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    if sample_rate != 16000 and len(audio) > 0:
        # Linear resample fallback if an external WAV isn't 16 kHz
        target_len = int(round(len(audio) * (16000.0 / sample_rate)))
        old_idx = np.linspace(0.0, len(audio) - 1, num=len(audio))
        new_idx = np.linspace(0.0, len(audio) - 1, num=target_len)
        audio = np.interp(new_idx, old_idx, audio).astype(np.float32)
        duration = len(raw) / float(channels * sample_width * sample_rate)
    else:
        duration = len(audio) / 16000.0
    return audio, duration


def _batch_worker_main(
    wav_path_str: str,
    out_queue: multiprocessing.Queue,
    model_name: str,
    device: str,
    compute_type: str,
) -> None:
    """One-shot child worker for Batch Mode; exits immediately upon completion."""
    try:
        out_queue.put({"type": "status", "message": f"Loading {model_name}..."})
        model = _load_whisper_model(model_name, device, compute_type)
        out_queue.put({"type": "ready", "model": model_name})

        audio, duration = _load_wav_float32(wav_path_str)
        segments, info = model.transcribe(
            audio,
            language="en",
            beam_size=3,
            vad_filter=True,
            condition_on_previous_text=False,
        )
        duration = float(getattr(info, "duration", duration) or duration)
        for seg in segments:
            text = " ".join(seg.text.strip().split())
            if text:
                out_queue.put(
                    {
                        "type": "segment",
                        "start": float(seg.start),
                        "end": float(seg.end),
                        "text": text,
                        "duration": duration,
                    }
                )
        out_queue.put({"type": "done", "duration": duration})
    except Exception as exc:
        out_queue.put({"type": "error", "message": f"Batch transcription error: {exc}"})


class WhisperProcessHandle:
    """Manages an isolated Whisper worker process with strict cleanup on stop/close."""

    def __init__(self) -> None:
        self._ctx = multiprocessing.get_context("spawn")
        self._proc: multiprocessing.Process | None = None
        self._in_queue: multiprocessing.Queue | None = None
        self._out_queue: multiprocessing.Queue | None = None

    @property
    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.is_alive()

    def start_live(
        self, model_name: str, device: str = "cuda", compute_type: str = "int8_float16"
    ) -> None:
        self.stop()
        self._in_queue = self._ctx.Queue(maxsize=32)
        self._out_queue = self._ctx.Queue()
        self._proc = self._ctx.Process(
            target=_live_worker_main,
            args=(self._in_queue, self._out_queue, model_name, device, compute_type),
            daemon=True,
        )
        self._proc.start()

    def start_batch(
        self,
        wav_path: Path,
        model_name: str,
        device: str = "cuda",
        compute_type: str = "int8_float16",
    ) -> None:
        self.stop()
        self._in_queue = None
        self._out_queue = self._ctx.Queue()
        self._proc = self._ctx.Process(
            target=_batch_worker_main,
            args=(str(wav_path), self._out_queue, model_name, device, compute_type),
            daemon=True,
        )
        self._proc.start()

    def submit_chunk(self, pcm_bytes: bytes, start_sec: float, end_sec: float) -> None:
        if self._in_queue is None or not self.is_alive:
            return
        try:
            self._in_queue.put_nowait((pcm_bytes, start_sec, end_sec))
        except queue.Full:
            pass

    def finish_live_input(self) -> None:
        """Signal the live worker to drain queued chunks and exit."""
        if self._in_queue is not None and self.is_alive:
            try:
                self._in_queue.put(None, timeout=1.0)
            except Exception:
                pass

    def poll_events(self) -> list[dict[str, Any]]:
        """Non-blocking drain of all pending worker events."""
        events: list[dict[str, Any]] = []
        if self._out_queue is None:
            return events
        while True:
            try:
                events.append(self._out_queue.get_nowait())
            except queue.Empty:
                break
            except Exception:
                break
        return events

    def stop(self, timeout: float = 2.0) -> None:
        """Stop the child worker process so CUDA VRAM is released immediately."""
        if self._proc is None:
            return
        if self._in_queue is not None and self._proc.is_alive():
            try:
                self._in_queue.put_nowait(None)
            except Exception:
                pass
        self._proc.join(timeout=timeout)
        if self._proc.is_alive():
            self._proc.terminate()
            self._proc.join(timeout=1.5)
        if self._proc.is_alive():
            self._proc.kill()
            self._proc.join(timeout=1.0)
        self._proc = None
        self._in_queue = None

