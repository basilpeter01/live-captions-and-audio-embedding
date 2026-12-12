"""Tests for manual incremental LanceDB indexing and vector search."""

from pathlib import Path

import numpy as np

from audio_embedder.rag.store import VectorStore


class _FakeEmbedder:
    """Deterministic keyword-hash 4D embedder for unit tests."""

    @staticmethod
    def _vec(text: str) -> np.ndarray:
        lower = text.lower()
        v = np.array(
            [
                float("backprop" in lower or "gradient" in lower or "neural" in lower),
                float("pipewire" in lower or "audio" in lower or "sink" in lower),
                float("lancedb" in lower or "vector" in lower),
                0.25,
            ],
            dtype=np.float32,
        )
        norm = np.linalg.norm(v)
        return v / norm if norm > 0 else v

    def embed(self, texts: list[str]):
        for t in texts:
            yield self._vec(t)

    def query_embed(self, query: str):
        yield self._vec(query)


def test_status_does_not_create_embeds_dir(tmp_path: Path) -> None:
    tx = tmp_path / "transcripts"
    em = tmp_path / "embeds"
    tx.mkdir()
    (tx / "lec1.txt").write_text("[00:00:01] Neural networks use gradients.\n", encoding="utf-8")

    store = VectorStore(tx, em, embedder=_FakeEmbedder())
    status = store.get_status()
    assert not em.exists()
    assert status.db_exists is False
    assert status.total_files == 1
    assert status.pending_files == 1


def test_incremental_index_update_delete_and_search(tmp_path: Path) -> None:
    tx = tmp_path / "transcripts"
    em = tmp_path / "embeds"
    tx.mkdir()

    f1 = tx / "ml.txt"
    f1.write_text(
        "[00:00:05] Backpropagation computes gradients in neural networks.\n",
        encoding="utf-8",
    )
    f2 = tx / "linux.txt"
    f2.write_text(
        "[00:00:10] PipeWire captures system audio from the monitor sink.\n",
        encoding="utf-8",
    )

    store = VectorStore(tx, em, embedder=_FakeEmbedder())
    s1 = store.index_transcripts()
    assert s1.indexed_files == 2
    assert s1.skipped_files == 0
    assert s1.total_chunks == 2

    # Second run skips unchanged files
    s2 = store.index_transcripts()
    assert s2.indexed_files == 0
    assert s2.skipped_files == 2

    # Search finds matching source file & timestamp
    hits = store.search("how does backpropagation work?", top_k=2)
    assert len(hits) == 2
    assert hits[0].source_file == "ml.txt"
    assert hits[0].start_timestamp == "00:00:05"

    # Modifying f1 and deleting f2 updates LanceDB cleanly
    f1.write_text(
        "[00:01:00] LanceDB stores vector embeddings in a folder.\n",
        encoding="utf-8",
    )
    f2.unlink()
    s3 = store.index_transcripts()
    assert s3.indexed_files == 1
    assert s3.removed_files == 1
    assert s3.total_chunks == 1

    hits2 = store.search("lancedb vector", top_k=2)
    assert len(hits2) == 1
    assert hits2[0].source_file == "ml.txt"
    assert hits2[0].start_timestamp == "00:01:00"

