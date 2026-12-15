from app.memory.store import MemoryStore


def test_remember_dedupes_identical_content_in_memory() -> None:
    store = MemoryStore(backend="memory")

    first = store.remember("User: My project name is Atlas", kind="episodic")
    second = store.remember("User: My project name is Atlas", kind="episodic")

    assert first is not None
    assert first == second
    assert len(store._items) == 1
