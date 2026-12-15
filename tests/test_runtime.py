from fastapi.testclient import TestClient

from app.api import routes
from app.main import app
from app.runtime.jobs import JobStore
from app.runtime.scheduler import JobScheduler


def test_job_store_enqueue_claim_complete(tmp_path) -> None:
    store = JobStore(str(tmp_path / "jobs.db"))
    job_id = store.enqueue("chat", {"message": "hello"})

    assert store.get(job_id)["status"] == "queued"

    claimed = store.claim_next()
    assert claimed is not None
    assert claimed["id"] == job_id
    assert claimed["attempts"] == 1

    store.complete(job_id, {"reply": "ok"})
    assert store.get(job_id)["status"] == "succeeded"
    assert store.claim_next() is None


def test_job_store_retries_then_dead(tmp_path) -> None:
    store = JobStore(str(tmp_path / "jobs.db"))
    job_id = store.enqueue("chat", {"message": "hello"}, max_attempts=2)

    first = store.claim_next()
    assert first is not None
    store.fail(job_id, "boom")
    assert store.get(job_id)["status"] == "failed"
    assert store.get(job_id)["next_run_at"] > 0

    # Make the retry immediately due for deterministic testing.
    with store._lock:
        store._conn.execute("UPDATE jobs SET next_run_at = 0 WHERE id = ?", (job_id,))
        store._conn.commit()

    second = store.claim_next()
    assert second is not None
    store.fail(job_id, "boom")
    assert store.get(job_id)["status"] == "dead"


def test_scheduler_processes_one_job(tmp_path) -> None:
    store = JobStore(str(tmp_path / "jobs.db"))
    store.enqueue("chat", {"message": "hello"})
    scheduler = JobScheduler(store, lambda job: {"reply": "ok"}, poll_interval_s=10)

    assert scheduler.tick_once() is True
    assert store.list()[0]["status"] == "succeeded"
    assert scheduler.tick_once() is False


def test_job_endpoints(tmp_path, monkeypatch) -> None:
    store = JobStore(str(tmp_path / "api.db"))
    monkeypatch.setattr(routes, "_job_store", store)
    monkeypatch.setattr(routes._scheduler, "store", store)
    client = TestClient(app)

    res = client.post("/jobs", json={"message": "hello"})
    assert res.status_code == 202
    job_id = res.json()["id"]

    assert client.get("/jobs").json()[0]["id"] == job_id
    assert client.get(f"/jobs/{job_id}").json()["status"] == "queued"

    retried = client.post(f"/jobs/{job_id}/retry")
    assert retried.status_code == 200
    assert retried.json()["status"] == "queued"

    runtime = client.get("/runtime/status").json()
    assert runtime["counts"]["queued"] >= 1
    assert "scheduler_running" in runtime
