from __future__ import annotations

import json
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional
from uuid import uuid4


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class JobStore:
    """Small durable SQLite job queue for background tasks."""

    def __init__(self, db_path: str = ".data/aether_jobs.sqlite3") -> None:
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    status TEXT NOT NULL,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    max_attempts INTEGER NOT NULL DEFAULT 3,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    next_run_at REAL NOT NULL DEFAULT 0,
                    last_error TEXT NOT NULL DEFAULT '',
                    result TEXT
                )
                """
            )
            self._conn.commit()

    def _row_to_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        item["payload"] = json.loads(item["payload"])
        item["result"] = json.loads(item["result"]) if item.get("result") else None
        return item

    def enqueue(
        self,
        kind: str,
        payload: dict[str, Any],
        max_attempts: int = 3,
    ) -> str:
        job_id = str(uuid4())
        now = _utc_now()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO jobs (id, kind, payload, status, attempts, max_attempts,
                                  created_at, updated_at, next_run_at, last_error, result)
                VALUES (?, ?, ?, 'queued', 0, ?, ?, ?, 0, '', NULL)
                """,
                (job_id, kind, json.dumps(payload), max(1, max_attempts), now, now),
            )
            self._conn.commit()
        return job_id

    def get(self, job_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return self._row_to_dict(row) if row else None

    def list(self, limit: int = 20) -> list[dict[str, Any]]:
        limit = max(1, min(limit, 100))
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def claim_next(self) -> Optional[dict[str, Any]]:
        now_epoch = time.time()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            row = self._conn.execute(
                """
                SELECT * FROM jobs
                WHERE status IN ('queued', 'failed') AND next_run_at <= ?
                ORDER BY created_at ASC
                LIMIT 1
                """,
                (now_epoch,),
            ).fetchone()
            if row is None:
                self._conn.commit()
                return None
            attempts = int(row["attempts"]) + 1
            self._conn.execute(
                "UPDATE jobs SET status = 'running', attempts = ?, updated_at = ? WHERE id = ?",
                (attempts, _utc_now(), row["id"]),
            )
            self._conn.commit()
            claimed = self._conn.execute("SELECT * FROM jobs WHERE id = ?", (row["id"],)).fetchone()
        return self._row_to_dict(claimed) if claimed else None

    def complete(self, job_id: str, result: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE jobs SET status = 'succeeded', result = ?, updated_at = ?, last_error = '' WHERE id = ?",
                (json.dumps(result), _utc_now(), job_id),
            )
            self._conn.commit()

    def fail(self, job_id: str, error: str) -> None:
        with self._lock:
            row = self._conn.execute("SELECT attempts, max_attempts FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if row is None:
                return
            attempts = int(row["attempts"])
            max_attempts = int(row["max_attempts"])
            if attempts < max_attempts:
                delay = 2 ** max(0, attempts - 1)
                self._conn.execute(
                    """
                    UPDATE jobs
                    SET status = 'failed', last_error = ?, next_run_at = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (error[:2000], time.time() + delay, _utc_now(), job_id),
                )
            else:
                self._conn.execute(
                    "UPDATE jobs SET status = 'dead', last_error = ?, updated_at = ? WHERE id = ?",
                    (error[:2000], _utc_now(), job_id),
                )
            self._conn.commit()

    def retry(self, job_id: str) -> bool:
        with self._lock:
            cursor = self._conn.execute(
                """
                UPDATE jobs
                SET status = 'queued', attempts = 0, next_run_at = 0,
                    last_error = '', updated_at = ?
                WHERE id = ?
                """,
                (_utc_now(), job_id),
            )
            self._conn.commit()
            return cursor.rowcount > 0

    def counts(self) -> dict[str, int]:
        with self._lock:
            rows = self._conn.execute("SELECT status, COUNT(*) AS n FROM jobs GROUP BY status").fetchall()
        return {str(r["status"]): int(r["n"]) for r in rows}
