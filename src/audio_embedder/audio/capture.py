"""PipeWire monitor audio capture using pw-record and pw-dump."""

from __future__ import annotations

import json
import shutil
import signal
import subprocess
import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np


@dataclass(frozen=True, slots=True)
class AudioSink:
    """Selectable PipeWire output sink whose monitor stream will be recorded."""

    target: str | None
    label: str


def list_audio_sinks() -> list[AudioSink]:
    """Return available PipeWire Audio/Sink targets with a default entry first."""
    sinks = [AudioSink(target=None, label="Default System Audio (Auto Monitor)")]
    if not shutil.which("pw-dump"):
        return sinks

    try:
        proc = subprocess.run(
            ["pw-dump"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return sinks
        nodes = json.loads(proc.stdout)
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
        return sinks

    for node in nodes:
        if node.get("type") != "PipeWire:Interface:Node":
            continue
        props = (node.get("info") or {}).get("props") or {}
        if props.get("media.class") != "Audio/Sink":
            continue
        node_name = props.get("node.name")
        desc = props.get("node.description") or props.get("node.nick") or node_name
        if node_name:
            sinks.append(AudioSink(target=str(node_name), label=str(desc)))

    return sinks


def pcm_rms(pcm_bytes: bytes) -> float:
    """Compute int16 RMS amplitude for a raw PCM byte buffer."""
    if len(pcm_bytes) < 2:
        return 0.0
    samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32)
    return float(np.sqrt(np.mean(samples * samples)))


class PipeWireCapture:
    """Captures internal system audio via `pw-record` into a WAV file and optional callback."""

    def __init__(
        self,
        wav_path: Path,
        sample_rate: int = 16000,
        channels: int = 1,
        target_sink: str | None = None,
        on_pcm: Callable[[bytes, float], None] | None = None,
        on_error: Callable[[str], None] | None = None,
    ) -> None:
        self.wav_path = wav_path
        self.sample_rate = sample_rate
        self.channels = channels
        self.target_sink = target_sink
        self.on_pcm = on_pcm
        self.on_error = on_error

        self._proc: subprocess.Popen[bytes] | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._total_frames = 0
        self._started_at: float | None = None

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    @property
    def elapsed_seconds(self) -> float:
        if self._total_frames > 0:
            return self._total_frames / float(self.sample_rate)
        if self._started_at is not None:
            return max(0.0, time.monotonic() - self._started_at)
        return 0.0

    def start(self) -> None:
        """Start `pw-record` capturing the selected PipeWire sink monitor."""
        if not shutil.which("pw-record"):
            raise RuntimeError("`pw-record` was not found. Ensure PipeWire tools are installed.")
        if self.is_running:
            raise RuntimeError("Audio capture is already running.")

        self.wav_path.parent.mkdir(parents=True, exist_ok=True)
        self._stop_event.clear()
        self._total_frames = 0

        cmd = [
            "pw-record",
            "-P",
            "{ stream.capture.sink=true }",
            f"--rate={self.sample_rate}",
            f"--channels={self.channels}",
            "--format=s16",
        ]
        if self.target_sink:
            cmd.append(f"--target={self.target_sink}")
        cmd.append("-")

        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        self._started_at = time.monotonic()
        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        self._thread.start()

    def _read_loop(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        # ~100ms chunks at 16 kHz mono s16le = 3200 bytes
        read_size = max(640, int(self.sample_rate * self.channels * 2 * 0.1))
        wav_file: wave.Wave_write | None = None
        leftover = b""

        try:
            wav_file = wave.open(str(self.wav_path), "wb")
            wav_file.setnchannels(self.channels)
            wav_file.setsampwidth(2)
            wav_file.setframerate(self.sample_rate)

            while not self._stop_event.is_set():
                chunk = self._proc.stdout.read(read_size)
                if not chunk:
                    break
                data = leftover + chunk
                frame_bytes = self.channels * 2
                usable = (len(data) // frame_bytes) * frame_bytes
                leftover = data[usable:]
                aligned = data[:usable]
                if not aligned:
                    continue

                wav_file.writeframes(aligned)
                self._total_frames += len(aligned) // frame_bytes
                rms = pcm_rms(aligned)
                if self.on_pcm is not None:
                    self.on_pcm(aligned, rms)
        except Exception as exc:  # pragma: no cover - defensive runtime handling
            if self.on_error is not None:
                self.on_error(f"Audio capture error: {exc}")
        finally:
            if wav_file is not None:
                try:
                    wav_file.close()
                except Exception:
                    pass
            if self._proc is not None and self._proc.poll() not in (None, 0):
                if not self._stop_event.is_set() and self._proc.stderr is not None:
                    err = self._proc.stderr.read().decode("utf-8", errors="replace").strip()
                    if err and self.on_error is not None:
                        self.on_error(f"pw-record stopped unexpectedly: {err}")

    def stop(self) -> float:
        """Stop recording cleanly, close the WAV header, and return duration in seconds."""
        self._stop_event.set()
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.send_signal(signal.SIGINT)
                self._proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=1.5)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait(timeout=1.0)
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)

        duration = self.elapsed_seconds
        self._proc = None
        self._thread = None
        return duration

