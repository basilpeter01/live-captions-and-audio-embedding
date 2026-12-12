"""Manual CPU embeddings (fastembed) and portable LanceDB storage in ./embeds/."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import lancedb

from audio_embedder.rag.chunker import chunk_transcript, compute_file_hash


@dataclass(frozen=True, slots=True)
class IndexStatus:
    """Read-only summary of ./transcripts vs ./embeds/lancedb without mutating disk."""

    db_exists: bool
    total_files: int
    indexed_files: int
    pending_files: int
    removed_files: int
    total_chunks: int


@dataclass(frozen=True, slots=True)
class IndexSummary:
    """Result returned after a manual indexing run."""

    indexed_files: int
    skipped_files: int
    removed_files: int
    added_chunks: int
    total_chunks: int


@dataclass(frozen=True, slots=True)
class SearchResult:
    """One retrieved transcript chunk from LanceDB."""

    source_file: str
    start_timestamp: str
    end_timestamp: str
    chunk_index: int
    score: float
    text: str


def _sql_quote(value: str) -> str:
    return value.replace("'", "''")


class VectorStore:
    """Incremental, manual-only LanceDB vector store backed by CPU fastembed."""

    TABLE_NAME = "transcript_chunks"

    def __init__(
        self,
        transcripts_dir: Path,
        embeds_dir: Path,
        model_name: str = "BAAI/bge-small-en-v1.5",
        cache_dir: Path | None = None,
        max_chars: int = 700,
        overlap_lines: int = 1,
        embedder: Any | None = None,
    ) -> None:
        self.transcripts_dir = transcripts_dir
        self.embeds_dir = embeds_dir
        self.model_name = model_name
        self.cache_dir = cache_dir or (Path.home() / ".cache" / "fastembed")
        self.max_chars = max_chars
        self.overlap_lines = overlap_lines
        self._embedder = embedder

    @property
    def lancedb_dir(self) -> Path:
        return self.embeds_dir / "lancedb"

    @property
    def manifest_path(self) -> Path:
        return self.embeds_dir / "manifest.json"

    def _get_embedder(self) -> Any:
        if self._embedder is None:
            from fastembed import TextEmbedding

            self.cache_dir.mkdir(parents=True, exist_ok=True)
            self._embedder = TextEmbedding(
                model_name=self.model_name,
                cache_dir=str(self.cache_dir),
            )
        return self._embedder

    def _load_manifest(self) -> dict[str, dict[str, Any]]:
        if not self.manifest_path.is_file():
            return {}
        try:
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            files = data.get("files", {})
            return files if isinstance(files, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def _save_manifest(self, files: dict[str, dict[str, Any]]) -> None:
        self.embeds_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": self.model_name,
            "files": files,
        }
        tmp_path = self.manifest_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp_path.replace(self.manifest_path)

    def _open_table(self, db: lancedb.DBConnection):
        try:
            return db.open_table(self.TABLE_NAME)
        except Exception:
            return None

    def get_status(self) -> IndexStatus:
        """Inspect indexing state without creating ./embeds/."""
        txt_files = (
            sorted(self.transcripts_dir.glob("*.txt"))
            if self.transcripts_dir.is_dir()
            else []
        )
        manifest = self._load_manifest()
        current_names = {p.name for p in txt_files}

        indexed_count = 0
        pending_count = 0
        for path in txt_files:
            entry = manifest.get(path.name)
            if entry and entry.get("file_hash") == compute_file_hash(path):
                indexed_count += 1
            else:
                pending_count += 1

        removed_count = len(set(manifest.keys()) - current_names)
        total_chunks = sum(int(entry.get("chunks", 0)) for entry in manifest.values())
        return IndexStatus(
            db_exists=self.lancedb_dir.is_dir(),
            total_files=len(txt_files),
            indexed_files=indexed_count,
            pending_files=pending_count,
            removed_files=removed_count,
            total_chunks=total_chunks,
        )

    def index_transcripts(
        self,
        on_progress: Callable[[str], None] | None = None,
    ) -> IndexSummary:
        """Manually embed new/changed ./transcripts/*.txt files into ./embeds/lancedb."""
        txt_files = (
            sorted(self.transcripts_dir.glob("*.txt"))
            if self.transcripts_dir.is_dir()
            else []
        )
        manifest = self._load_manifest()
        current_by_name = {p.name: p for p in txt_files}

        removed_names = sorted(set(manifest.keys()) - set(current_by_name.keys()))
        to_process: list[tuple[Path, str]] = []
        skipped = 0

        for path in txt_files:
            fhash = compute_file_hash(path)
            prev = manifest.get(path.name)
            if prev and prev.get("file_hash") == fhash:
                skipped += 1
            else:
                to_process.append((path, fhash))

        if not to_process and not removed_names:
            total_chunks = sum(int(v.get("chunks", 0)) for v in manifest.values())
            if on_progress:
                on_progress("All transcripts are already up to date.")
            return IndexSummary(
                indexed_files=0,
                skipped_files=skipped,
                removed_files=0,
                added_chunks=0,
                total_chunks=total_chunks,
            )

        self.lancedb_dir.mkdir(parents=True, exist_ok=True)
        db = lancedb.connect(str(self.lancedb_dir))
        table = self._open_table(db)

        # Remove stale rows for deleted or modified files
        stale_names = removed_names + [p.name for p, _ in to_process if p.name in manifest]
        if table is not None and stale_names:
            for name in stale_names:
                table.delete(f"source_file = '{_sql_quote(name)}'")
        for name in removed_names:
            manifest.pop(name, None)

        added_chunks = 0
        indexed_files = 0
        embedder = self._get_embedder() if to_process else None

        for path, fhash in to_process:
            if on_progress:
                on_progress(f"Chunking & embedding {path.name} on CPU...")
            chunks = chunk_transcript(
                path,
                max_chars=self.max_chars,
                overlap_lines=self.overlap_lines,
            )
            if not chunks:
                manifest[path.name] = {"file_hash": fhash, "chunks": 0}
                indexed_files += 1
                continue

            assert embedder is not None
            vectors = list(embedder.embed([c.text for c in chunks]))
            rows = [
                {
                    "vector": vec.tolist() if hasattr(vec, "tolist") else list(vec),
                    "source_file": chunk.source_file,
                    "file_hash": chunk.file_hash,
                    "chunk_index": chunk.chunk_index,
                    "start_timestamp": chunk.start_timestamp,
                    "end_timestamp": chunk.end_timestamp,
                    "text": chunk.text,
                }
                for chunk, vec in zip(chunks, vectors, strict=True)
            ]

            if table is None:
                table = db.create_table(self.TABLE_NAME, rows)
            else:
                table.add(rows)

            manifest[path.name] = {"file_hash": fhash, "chunks": len(rows)}
            added_chunks += len(rows)
            indexed_files += 1

        self._save_manifest(manifest)
        total_chunks = table.count_rows() if table is not None else 0
        return IndexSummary(
            indexed_files=indexed_files,
            skipped_files=skipped,
            removed_files=len(removed_names),
            added_chunks=added_chunks,
            total_chunks=total_chunks,
        )

    def search(
        self, query: str, top_k: int = 5, min_score: float = 0.0
    ) -> list[SearchResult]:
        """Search indexed chunks in ./embeds/lancedb using CPU query embeddings."""
        cleaned = query.strip()
        if not cleaned or not self.lancedb_dir.is_dir():
            return []

        db = lancedb.connect(str(self.lancedb_dir))
        table = self._open_table(db)
        if table is None or table.count_rows() == 0:
            return []

        embedder = self._get_embedder()
        if hasattr(embedder, "query_embed"):
            q_vec = next(iter(embedder.query_embed(cleaned)))
        else:
            q_vec = next(iter(embedder.embed([cleaned])))
        q_list = q_vec.tolist() if hasattr(q_vec, "tolist") else list(q_vec)

        rows = table.search(q_list).metric("cosine").limit(max(1, top_k)).to_list()
        results: list[SearchResult] = []
        for row in rows:
            distance = float(row.get("_distance", 1.0))
            score = max(0.0, min(1.0, 1.0 - distance))
            if score < min_score:
                continue
            results.append(
                SearchResult(
                    source_file=str(row["source_file"]),
                    start_timestamp=str(row["start_timestamp"]),
                    end_timestamp=str(row["end_timestamp"]),
                    chunk_index=int(row["chunk_index"]),
                    score=score,
                    text=str(row["text"]),
                )
            )
        return results
