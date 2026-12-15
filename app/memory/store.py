from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional
from uuid import uuid4


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


@dataclass
class MemoryItem:
    id: str
    kind: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=_utc_now_iso)
    score: float = 0.0
    source: str = "memory"  # exact|vector|hybrid|memory


class MemoryStore:
    """Memory layer with auto backend selection.

    Backends:
    - postgres: PostgreSQL + pgvector (when available/configured)
    - memory: in-process fallback (dev/tests)
    - disabled: no-op
    """

    def __init__(self, database_url: str = "", backend: str = "auto") -> None:
        self.database_url = database_url
        self.backend_requested = backend
        self.backend = "disabled"
        self._pg = None
        self._items: list[MemoryItem] = []
        self.last_error: Optional[str] = None
        self._init_backend()

    def _init_backend(self) -> None:
        if self.backend_requested == "disabled":
            self.backend = "disabled"
            return

        if self.backend_requested in {"auto", "postgres"} and self.database_url:
            try:
                import psycopg  # type: ignore

                self._pg = psycopg.connect(self.database_url, autocommit=True)
                self._ensure_pg_schema()
                self.backend = "postgres"
                return
            except Exception as e:
                self.last_error = f"{type(e).__name__}: {e}"
                self._pg = None
                if self.backend_requested == "postgres":
                    self.backend = "disabled"
                    return

        # fallback for dev/tests
        self.backend = "memory"

    def _ensure_pg_schema(self) -> None:
        assert self._pg is not None
        vector_available = False
        with self._pg.cursor() as cur:
            # pgvector is optional: exact search works without it.
            try:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
                vector_available = True
            except Exception:
                vector_available = False
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS memory_items (
                    id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    content TEXT NOT NULL,
                    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
                """
            )
            if vector_available:
                # Optional embedding column (dim chosen when first embedding is stored)
                cur.execute("ALTER TABLE memory_items ADD COLUMN IF NOT EXISTS embedding vector")

    @property
    def enabled(self) -> bool:
        return self.backend in {"postgres", "memory"}

    def status(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "enabled": self.enabled,
            "configured_database": bool(self.database_url),
            "last_error": self.last_error,
            "items": len(self._items) if self.backend == "memory" else None,
        }

    def remember(self, content: str, kind: str = "episodic", metadata: Optional[dict[str, Any]] = None) -> Optional[str]:
        content = content.strip()
        if not content or not self.enabled:
            return None
        if self.backend == "memory":
            for existing in self._items:
                if existing.kind == kind and existing.content == content:
                    return existing.id
            item = MemoryItem(id=str(uuid4()), kind=kind, content=content, metadata=metadata or {})
            self._items.append(item)
            return item.id
        if self.backend == "postgres":
            assert self._pg is not None
            with self._pg.cursor() as cur:
                cur.execute(
                    "SELECT id FROM memory_items WHERE kind = %s AND content = %s ORDER BY created_at DESC LIMIT 1",
                    (kind, content),
                )
                row = cur.fetchone()
                if row:
                    return str(row[0])
                item = MemoryItem(id=str(uuid4()), kind=kind, content=content, metadata=metadata or {})
                cur.execute(
                    "INSERT INTO memory_items (id, kind, content, metadata, created_at) VALUES (%s, %s, %s, %s::jsonb, %s)",
                    (item.id, item.kind, item.content, json.dumps(item.metadata), item.created_at),
                )
            return item.id
        return None

    def _search_memory_exact(self, query: str, limit: int) -> list[MemoryItem]:
        q = _normalize(query)
        if not q:
            return []
        terms = [t for t in re.split(r"\W+", q) if t]
        results: list[MemoryItem] = []
        for item in self._items:
            hay = _normalize(item.content)
            score = 0.0
            if q in hay:
                score += 2.0
            score += sum(0.2 for t in terms if t and t in hay)
            if score > 0:
                results.append(MemoryItem(**{**item.__dict__, "score": score, "source": "exact"}))
        results.sort(key=lambda x: (x.score, x.created_at), reverse=True)
        return results[:limit]

    def _search_postgres_exact(self, query: str, limit: int) -> list[MemoryItem]:
        assert self._pg is not None
        q = query.strip()
        terms = [t for t in re.split(r"\W+", _normalize(q)) if t]
        if not q or not terms:
            return []
        # Score full-phrase matches higher, then add a small score per matched term.
        score_expr = "(CASE WHEN content ILIKE %s THEN 2.0 ELSE 0.0 END)"
        score_expr += "".join(
            " + (CASE WHEN content ILIKE %s THEN 0.2 ELSE 0.0 END)" for _ in terms
        )
        where_expr = "content ILIKE %s" + "".join(
            " OR content ILIKE %s" for _ in terms
        )
        patterns = [f"%{q}%"] + [f"%{t}%" for t in terms]
        sql = f"""
                SELECT id, kind, content, metadata, created_at,
                       {score_expr} AS score
                FROM memory_items
                WHERE {where_expr}
                ORDER BY score DESC, created_at DESC
                LIMIT %s
                """
        with self._pg.cursor() as cur:
            cur.execute(sql, tuple(patterns + patterns + [limit]))
            rows = cur.fetchall()
        out: list[MemoryItem] = []
        for row in rows:
            out.append(
                MemoryItem(
                    id=str(row[0]),
                    kind=str(row[1]),
                    content=str(row[2]),
                    metadata=row[3] if isinstance(row[3], dict) else {},
                    created_at=str(row[4]),
                    score=float(row[5] or 0.0),
                    source="exact",
                )
            )
        return out

    def _search_postgres_vector(self, query: str, limit: int) -> list[MemoryItem]:
        # Placeholder for embedding-based search. Schema supports vector column;
        # embedding generation/provider will be wired in a later step.
        return []

    def search(self, query: str, limit: int = 5, mode: str = "hybrid") -> list[dict[str, Any]]:
        if not self.enabled or not query.strip():
            return []

        limit = max(1, min(limit, 20))
        exact: list[MemoryItem] = []
        vector: list[MemoryItem] = []

        if mode in {"exact", "hybrid"}:
            if self.backend == "memory":
                exact = self._search_memory_exact(query, limit)
            elif self.backend == "postgres":
                exact = self._search_postgres_exact(query, limit)

        if mode in {"vector", "hybrid"} and self.backend == "postgres":
            vector = self._search_postgres_vector(query, limit)

        merged: dict[str, MemoryItem] = {}
        for item in exact + vector:
            prev = merged.get(item.id)
            if prev is None or item.score > prev.score:
                merged[item.id] = item
                if prev is not None:
                    merged[item.id].source = "hybrid"
        # mark hybrid when item appeared in both lists
        exact_ids = {i.id for i in exact}
        vector_ids = {i.id for i in vector}
        for item_id in exact_ids & vector_ids:
            if item_id in merged:
                merged[item_id].source = "hybrid"

        ranked = sorted(merged.values(), key=lambda x: (x.score, x.created_at), reverse=True)[:limit]
        return [
            {
                "id": i.id,
                "kind": i.kind,
                "content": i.content,
                "metadata": i.metadata,
                "created_at": i.created_at,
                "score": i.score,
                "source": i.source,
            }
            for i in ranked
        ]
