from __future__ import annotations

import logging
import threading
from typing import Any, Callable, Optional

from app.runtime.jobs import JobStore

logger = logging.getLogger(__name__)


class JobScheduler:
    """Background worker that processes durable jobs with retry/backoff."""

    def __init__(
        self,
        store: JobStore,
        handler: Callable[[dict[str, Any]], dict[str, Any]],
        poll_interval_s: float = 2.0,
        enabled: bool = True,
    ) -> None:
        self.store = store
        self.handler = handler
        self.poll_interval_s = max(0.2, float(poll_interval_s))
        self.enabled = enabled
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if not self.enabled or self.running:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="aether-job-worker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.poll_interval_s + 1)
            self._thread = None

    def _loop(self) -> None:
        logger.info("Job scheduler started (poll_interval_s=%s)", self.poll_interval_s)
        while not self._stop.is_set():
            self.tick_once()
            self._stop.wait(self.poll_interval_s)
        logger.info("Job scheduler stopped")

    def tick_once(self) -> bool:
        """Process at most one due job. Returns True if a job was claimed."""
        job = self.store.claim_next()
        if job is None:
            return False
        job_id = job.get("id")
        kind = job.get("kind")
        logger.info("Job started id=%s kind=%s attempts=%s", job_id, kind, job.get("attempts"))
        try:
            result = self.handler(job)
            self.store.complete(job["id"], result)
            logger.info("Job succeeded id=%s kind=%s", job_id, kind)
        except Exception as e:
            logger.exception("Job failed id=%s kind=%s", job_id, kind)
            self.store.fail(job["id"], f"{type(e).__name__}: {e}")
        return True
