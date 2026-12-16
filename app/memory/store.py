from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional
from uuid import uuid4

from app.memory.embeddings import EmbeddingProvider, cosine_similarity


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
    embedding: list[float] = field(default_factory=list)


class MemoryStore:
    """Memory layer with backend and embedding fallback.

    Backends:
    - postgres: PostgreSQL (exact + local-vector hybrid in JSONB)
    - memory: in-process fallback (dev/tests)
    - disabled: no-op

    Vectors are stored as JSON arrays, so the server does not need pgvector.
    """

    def __init__(
        self,
        database_url: str = "",
        backend: str = "auto",
        embedding_provider: Optional[EmbeddingProvider] = None,
        embedding_provider_name: str = "hash",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        embedding_dim: int = 256,
        vector_enabled: bool = True,
    ) -> None:
        self.database_url = database_url
        self.backend_requested = backend
        self.backend = "disabled"
        self._pg = None
        self._items: list[MemoryItem] = []
        self.last_error: Optional[str] = None
        self.vector_enabled = vector_enabled
        self.embeddings = embedding_provider or EmbeddingProvider(
            provider=embedding_provider_name,
            model_name=embedding_model,
            dim=embedding_dim,
            enabled=vector_enabled,
        )
        self._vector_threshold = 0.05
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
        with self._pg.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS memory_items (
                    id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    content TEXT NOT NULL,
                    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    embedding JSONB
                )
                """
            )
            # Older builds may have created this column with a different type.
            # Keep exact search working even if vector storage is unavailable.
            try:
                cur.execute("ALTER TABLE memory_items ADD COLUMN IF NOT EXISTS embedding JSONB")
            except Exception as e:
                self.last_error = f"vector column unavailable: {type(e).__name__}: {e}"
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS chat_messages (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
                """
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_chat_messages_session_created ON chat_messages(session_id, created_at DESC)"
            )

    @property
    def enabled(self) -> bool:
        return self.backend in {"postgres", "memory"}

    def status(self) -> dict[str, Any]:
        info = self.embeddings.info()
        return {
            "backend": self.backend,
            "enabled": self.enabled,
            "configured_database": bool(self.database_url),
            "last_error": self.last_error,
            "items": len(self._items) if self.backend == "memory" else None,
            "vector_enabled": self.vector_enabled and info.provider != "disabled",
            "embedding_provider": info.provider,
            "embedding_dim": info.dim,
            "embedding_error": info.last_error,
        }

    def add_message(self, session_id: str, role: str, content: str, metadata: Optional[dict[str, Any]] = None) -> Optional[str]:
        session_id = (session_id or "").strip()
        role = (role or "").strip() or "user"
        content = (content or "").strip()
        if not session_id or not content or not self.enabled:
            return None
        item_id = str(uuid4())
        created_at = _utc_now_iso()
        meta = metadata or {}
        if self.backend == "memory":
            self._items.append(
                MemoryItem(
                    id=item_id,
                    kind="chat_message",
                    content=content,
                    metadata={"session_id": session_id, "role": role, **meta},
                    created_at=created_at,
                    source="chat",
                )
            )
            return item_id
        if self.backend == "postgres":
            assert self._pg is not None
            with self._pg.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO chat_messages (id, session_id, role, content, metadata, created_at)
                    VALUES (%s, %s, %s, %s, %s::jsonb, %s)
                    """,
                    (item_id, session_id, role, content, json.dumps(meta), created_at),
                )
            return item_id
        return None

    def get_recent_messages(self, session_id: str, limit: int = 10) -> list[dict[str, Any]]:
        session_id = (session_id or "").strip()
        if not session_id or not self.enabled or limit <= 0:
            return []
        limit = max(1, min(limit, 50))
        if self.backend == "memory":
            rows = [
                {
                    "role": str(i.metadata.get("role", "user")),
                    "content": i.content,
                    "created_at": i.created_at,
                }
                for i in self._items
                if i.kind == "chat_message" and i.metadata.get("session_id") == session_id
            ]
            rows.sort(key=lambda x: x["created_at"])
            return rows[-limit:]
        if self.backend == "postgres":
            assert self._pg is not None
            with self._pg.cursor() as cur:
                cur.execute(
                    """
                    SELECT role, content, created_at
                    FROM chat_messages
                    WHERE session_id = %s
                    ORDER BY created_at DESC
                    LIMIT %s
                    """,
                    (session_id, limit),
                )
                rows = cur.fetchall()
            out = [
                {"role": str(r[0]), "content": str(r[1]), "created_at": str(r[2])}
                for r in rows
            ]
            out.reverse()
            return out
        return []

    def _embed(self, text: str) -> list[float]:
        return self.embeddings.embed(text)

    def remember(self, content: str, kind: str = "episodic", metadata: Optional[dict[str, Any]] = None) -> Optional[str]:
        content = content.strip()
        if not content or not self.enabled:
            return None
        vector = self._embed(content)
        if self.backend == "memory":
            for existing in self._items:
                if existing.kind == kind and existing.content == content:
                    return existing.id
            item = MemoryItem(
                id=str(uuid4()),
                kind=kind,
                content=content,
                metadata=metadata or {},
                embedding=vector,
            )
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
                item = MemoryItem(
                    id=str(uuid4()),
                    kind=kind,
                    content=content,
                    metadata=metadata or {},
                    embedding=vector,
                )
                cur.execute(
                    """
                    INSERT INTO memory_items (id, kind, content, metadata, created_at, embedding)
                    VALUES (%s, %s, %s, %s::jsonb, %s, %s::jsonb)
                    """,
                    (
                        item.id,
                        item.kind,
                        item.content,
                        json.dumps(item.metadata),
                        item.created_at,
                        json.dumps(item.embedding),
                    ),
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

    def _search_memory_vector(self, query: str, limit: int) -> list[MemoryItem]:
        q_vector = self._embed(query)
        if not q_vector:
            return []
        results: list[MemoryItem] = []
        for item in self._items:
            if not item.embedding or len(item.embedding) != len(q_vector):
                continue
            score = cosine_similarity(q_vector, item.embedding)
            if score >= self._vector_threshold:
                results.append(MemoryItem(**{**item.__dict__, "score": score, "source": "vector"}))
        results.sort(key=lambda x: (x.score, x.created_at), reverse=True)
        return results[:limit]

    def _search_postgres_vector(self, query: str, limit: int) -> list[MemoryItem]:
        assert self._pg is not None
        q_vector = self._embed(query)
        if not q_vector:
            return []
        with self._pg.cursor() as cur:
            cur.execute(
                """
                SELECT id, kind, content, metadata, created_at, embedding
                FROM memory_items
                WHERE embedding IS NOT NULL
                """
            )
            rows = cur.fetchall()
        results: list[MemoryItem] = []
        for row in rows:
            raw = row[5]
            if isinstance(raw, str):
                try:
                    raw = json.loads(raw)
                except Exception:
                    continue
            if not isinstance(raw, list) or len(raw) != len(q_vector):
                continue
            vector = [float(v) for v in raw]
            score = cosine_similarity(q_vector, vector)
            if score < self._vector_threshold:
                continue
            results.append(
                MemoryItem(
                    id=str(row[0]),
                    kind=str(row[1]),
                    content=str(row[2]),
                    metadata=row[3] if isinstance(row[3], dict) else {},
                    created_at=str(row[4]),
                    score=score,
                    source="vector",
                    embedding=vector,
                )
            )
        results.sort(key=lambda x: (x.score, x.created_at), reverse=True)
        return results[:limit]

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

        if mode in {"vector", "hybrid"} and self.vector_enabled:
            if self.backend == "memory":
                vector = self._search_memory_vector(query, limit)
            elif self.backend == "postgres":
                vector = self._search_postgres_vector(query, limit)

        merged: dict[str, MemoryItem] = {}
        for item in exact + vector:
            prev = merged.get(item.id)
            if prev is None or item.score > prev.score:
                merged[item.id] = item
                if prev is not None:
                    merged[item.id].source = "hybrid"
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
