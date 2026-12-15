"""Memory layer placeholder.

Planned:
- PostgreSQL + pgvector
- exact + vector + hybrid retrieval
- working / short-term / long-term / episodic / semantic memory
"""


class MemoryStore:
    def __init__(self) -> None:
        self._enabled = False

    def search(self, query: str, limit: int = 5) -> list[dict]:
        # Placeholder: no retrieval yet.
        return []
