from __future__ import annotations

import sys
import types

from app.core.config import Settings
from app.llm.client import LLMClient


def test_clean_generation_removes_think_and_tool_tokens() -> None:
    raw = "<think>hidden reasoning</think>\n<tool_call>final answer</tool_call>"
    assert LLMClient._clean_generation(raw) == "final answer"


def test_mlx_load_uses_lora_adapter_when_configured(monkeypatch) -> None:
    calls: list[tuple[str, str | None]] = []
    mlx_lm = types.ModuleType("mlx_lm")

    def fake_load(model: str, adapter_path: str | None = None):
        calls.append((model, adapter_path))
        return object(), object()

    mlx_lm.load = fake_load  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx_lm", mlx_lm)

    settings = Settings(model_provider="mlx", lora_adapter_path="./adapters/aether-mm-lora")
    client = LLMClient(settings)
    client._load_mlx()

    assert calls == [(settings.model_id, "./adapters/aether-mm-lora")]


def test_training_data_files_are_valid_jsonl() -> None:
    import json

    for path in ("data/train.jsonl", "data/valid.jsonl"):
        count = 0
        with open(path, encoding="utf-8") as file:
            for line in file:
                item = json.loads(line)
                assert [m["role"] for m in item["messages"]] == ["system", "user", "assistant"]
                count += 1
        assert count > 0
