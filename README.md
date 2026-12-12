# Live Captions and Audio Embedding

A desktop utility for Linux that captures system audio via PipeWire, transcribes lectures locally with `faster-whisper`, and indexes transcripts into a local LanceDB vector store for search.

## Project Overview

Audio Embedder was built to make reviewing recorded lectures and study sessions easier without uploading audio or notes to external cloud services. It runs as a small floating window on the desktop that can expand into a full workspace window, recording system audio output to `.wav` files and generating timestamped `.txt` transcripts either live or in batch after recording stops. Once transcripts are saved, they can be manually indexed into a local RAG (Retrieval-Augmented Generation) pipeline using embeddings and LanceDB so specific topics can be searched by meaning rather than exact keywords.

## Features

- **Floating Window & Caption Overlay**: Always-on-top X11 window for starting, stopping, and monitoring recordings, along with an optional live caption bar.
- **Expanded Workspace Window**: Full window view for naming recordings, switching between Live and Batch transcription modes, viewing transcripts, triggering manual indexing, and searching indexed chunks.
- **System Audio Capture**: Records desktop audio output directly from the default PipeWire sink monitor (`16 kHz`, mono WAV) without needing a microphone loopback.
- **Live & Batch Transcription**:
  - **Live mode**: Uses RMS silence detection to split audio into `2.5s–7.5s` chunks and streams timestamped lines as the lecture runs (`distil-small.en`).
  - **Batch mode**: Records the full session first and transcribes the complete `.wav` file afterward (`distil-medium.en`).
- **Local RAG Indexing & Search**: Chunks timestamped transcripts with line overlap, generates embeddings on the CPU, and stores them in `./embeds/lancedb` for semantic retrieval.
- **SHA-256 Change Detection**: Tracks a SHA-256 hash for every transcript in `./embeds/manifest.json` so re-indexing skips unchanged files, updates modified ones, and removes deleted files from LanceDB.
- **CLI Subcommands**: Supports `audio-embedder index` and `audio-embedder search "<query>"` for running indexing and retrieval directly from the terminal.

## Tech Stack

| Layer | Tool / Library | Purpose |
| :--- | :--- | :--- |
| **Language & Runtime** | Python 3.11+ | Core application and CLI |
| **GUI Framework** | PySide6 (`>=6.7.0`) | Floating pill, caption bar, and workspace window on X11 |
| **Audio Capture** | PipeWire (`pw-record`, `pactl`) | Capturing default sink monitor audio at 16 kHz mono |
| **Speech-to-Text** | `faster-whisper` (`>=1.1.0`), CUDA (`int8_float16`) | Subprocess Whisper transcription (`distil-small.en` / `distil-medium.en`) |
| **Embeddings** | `fastembed` (`>=0.4.0`, `BAAI/bge-small-en-v1.5`) | Local CPU text embedding generation |
| **Vector Database** | `lancedb` (`>=0.15.0`) | Local vector storage and similarity search |
| **Testing** | `pytest` (`>=8.0.0`) | Unit tests for config, capture, VAD/chunking, writer, and store |

## Getting Started

### Prerequisites

- **OS**: Linux running X11 (or XWayland with `QT_QPA_PLATFORM=xcb`)
- **System Packages**:
  - PipeWire (`pw-record`, `pactl`)
  - `libxcb-cursor0` (required by Qt 6.5+ on X11):
    ```bash
    sudo apt update && sudo apt install -y libxcb-cursor0
    ```
- **GPU**: NVIDIA GPU with CUDA 12 runtime libraries (`nvidia-cublas-cu12` and `nvidia-cudnn-cu12` are included in Python dependencies). The default settings are tuned for a 4 GB VRAM laptop GPU (tested on an NVIDIA RTX 3050).
- **Python**: 3.11 or newer

### Compatibility on Other Machines

This project was built and tested on an X11 Linux laptop with PipeWire and an NVIDIA RTX 3050 (4 GB VRAM). If you are running on different hardware:

- **CPU-only or non-NVIDIA GPUs (AMD / Intel)**: Vector indexing and search (`fastembed` + `LanceDB`) already run on the CPU and work without an NVIDIA GPU. However, `faster-whisper` defaults to `device = "cuda"` and `compute_type = "int8_float16"`, which will fail on non-NVIDIA systems. To run transcription on the CPU instead, update `device` to `"cpu"` and `compute_type` to `"int8"` in `src/audio_embedder/config.py`. Batch transcription works well on CPU; live mode may lag depending on CPU speed.
- **Wayland**: The floating pill and caption bar use X11 window flags, so Wayland users should run under XWayland (`QT_QPA_PLATFORM=xcb`).
- **Non-PipeWire Audio**: Audio capture relies on `pw-record` and `pactl`, so PulseAudio-only or non-Linux systems are not supported without changing the capture module.

### Installation

1. Clone the repository and move into the project directory:
   ```bash
   git clone <repository-url>
   cd audio-embedder
   ```

2. Create and activate a virtual environment:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. Install the package and development dependencies:
   ```bash
   pip install -e ".[dev]"
   ```

4. Run the test suite to verify the installation:
   ```bash
   pytest
   ```

### Configuration & Usage

Audio Embedder anchors its output directories to the current working directory (`cwd`) where you launch it:

- `./recordings/` — Raw `.wav` audio files
- `./transcripts/` — Timestamped `.txt` transcripts
- `./embeds/lancedb/` — Portable local vector database (only created when you run indexing; the `./embeds/` folder can be copied or shared with `./transcripts/`)

Run the GUI from whichever course or project folder you want to store your notes in:

```bash
audio-embedder
```

Or run indexing and search from the CLI in that same folder:

```bash
# Index all transcripts in ./transcripts/
audio-embedder index

# Search indexed chunks
audio-embedder search "binary search tree" --top-k 5
```

Default settings (models, chunking bounds, and minimum similarity score `0.65`) are defined in `AppConfig` inside `src/audio_embedder/config.py`.

## Models Used

| Model | Source / Runtime | Role |
| :--- | :--- | :--- |
| `distil-small.en` | Systran CTranslate2 (via `faster-whisper`) | Default live-mode transcription on CUDA (`int8_float16`) |
| `distil-medium.en` | Systran CTranslate2 (via `faster-whisper`) | Default batch-mode transcription on CUDA (`int8_float16`) |
| `distil-large-v3` *(optional)* | Systran CTranslate2 (via `faster-whisper`) | Optional high-accuracy batch-mode model selectable in the workspace UI |
| `Silero VAD` | Built into `faster-whisper` (`vad_filter=True`) | Filters out silence/non-speech before Whisper inference |
| `BAAI/bge-small-en-v1.5` | BAAI (via `fastembed`, cached in `~/.cache/fastembed`) | CPU embeddings for transcript chunks and search queries |

## How It Works

1. **Audio Capture**: When a recording starts, `SessionController` spawns `pw-record` against the active PipeWire sink monitor and writes a `16 kHz` mono `.wav` file to `./recordings/`.
2. **Transcription Worker**: A separate subprocess runs `faster-whisper` on CUDA (`int8_float16`) so GPU model loading and inference do not block the PySide6 UI thread, and exiting the subprocess frees all VRAM when recording stops.
   - In **Live** mode, an RMS energy gate (`live_silence_rms`, `live_silence_sec`) cuts audio into short segments between `2.5s` and `7.5s`, sending each segment to the worker and appending timestamped lines to `./transcripts/<name>.txt` and the caption bar.
   - In **Batch** mode, the worker transcribes the complete `.wav` file after recording stops.
3. **Hashing, Chunking & Indexing**: Triggering **Index** (via the workspace UI or `audio-embedder index`) computes a SHA-256 hash of each file in `./transcripts/*.txt` and compares it against `./embeds/manifest.json`. Unchanged files are skipped, deleted files are purged from the database, and new or edited files are split into overlapping chunks (up to `700` characters with `1` overlapping line), embedded on the CPU with `BAAI/bge-small-en-v1.5`, and written to `./embeds/lancedb`.
4. **Vector Search**: Queries are embedded with the same model and matched against LanceDB, returning the top chunks above the similarity threshold along with their source filename and timestamp range.

## Known Limitations & Future Improvements

- **X11 Windowing Assumption**: The floating pill and caption bar rely on X11 window flags and `libxcb-cursor0`; native Wayland sessions are not directly supported without XWayland.
- **Hardware & Audio Stack Coupling**: Default configuration is tuned for an RTX 3050 (4 GB VRAM) with CUDA (`int8_float16`) and PipeWire (`pw-record`/`pactl`), so CPU-only or non-NVIDIA machines require switching `device` and `compute_type` in `src/audio_embedder/config.py` and do not get GPU acceleration out of the box.
- **Retrieval-Only RAG (No Answer Synthesis)**: The RAG pipeline currently handles chunking, embedding, and vector retrieval—returning matching transcript chunks and timestamps rather than generating summarized answers. Adding an optional local LLM step or exporting matched excerpts directly to Markdown study notes would be a practical next step.

## License & Acknowledgments

This project is open source for educational and personal use. Built with [PySide6](https://doc.qt.io/qtforpython-6/), [faster-whisper](https://github.com/SYSTRAN/faster-whisper), [fastembed](https://github.com/qdrant/fastembed), and [LanceDB](https://lancedb.com/).

