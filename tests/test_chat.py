from fastapi.testclient import TestClient

from app.main import app
from app.api import routes


class FakeLLM:
    def generate(self, prompt: str):
        class R:
            text = "ok"
            model_id = "fake-model"
            used_fallback = False
        return R()


def test_chat_placeholder() -> None:
    routes._orchestrator.llm = FakeLLM()
    client = TestClient(app)
    res = client.post("/chat", json={"message": "build a plan for AETHER"})
    assert res.status_code == 200
    body = res.json()
    assert body["reply"] == "ok"
    assert body["intent"] in {"build", "plan", "chat", "memory"}
    assert isinstance(body["plan"], list)
