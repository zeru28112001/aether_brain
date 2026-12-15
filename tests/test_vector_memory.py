import math

from app.memory.embeddings import hash_embed
from app.memory.store import MemoryStore


def test_hash_embedding_is_normalized_and_deterministic() -> None:
    first = hash_embed("My project name is Atlas", dim=128)
    second = hash_embed("My project name is Atlas", dim=128)

    assert first == second
    assert len(first) == 128
    assert math.isclose(math.sqrt(sum(v * v for v in first)), 1.0, rel_tol=1e-6)


def test_vector_search_finds_stored_fact() -> None:
    store = MemoryStore(
        backend="memory",
        vector_enabled=True,
        embedding_provider_name="hash",
        embedding_dim=128,
    )
    store.remember("My project name is Atlas", kind="episodic")

    hits = store.search("project name Atlas", limit=5, mode="vector")

    assert len(hits) >= 1
    assert hits[0]["content"] == "My project name is Atlas"
    assert hits[0]["source"] == "vector"
    assert hits[0]["score"] > 0


def test_hybrid_search_marks_overlapping_hit() -> None:
    store = MemoryStore(
        backend="memory",
        vector_enabled=True,
        embedding_provider_name="hash",
        embedding_dim=128,
    )
    store.remember("My project name is Atlas", kind="episodic")

    hits = store.search("My project name is Atlas", limit=5, mode="hybrid")

    assert len(hits) >= 1
    assert hits[0]["source"] == "hybrid"
