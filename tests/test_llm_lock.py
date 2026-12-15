import sys
import types

from app.core.config import Settings
from app.llm.client import LLMClient


class _RecordingLock:
    def __init__(self) -> None:
        self.entered = 0

    def __enter__(self) -> "_RecordingLock":
        self.entered += 1
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


def test_mlx_generation_holds_process_lock(monkeypatch) -> None:
    lock = _RecordingLock()
    original = LLMClient._mlx_lock
    LLMClient._mlx_lock = lock  # type: ignore[assignment]

    mlx_core = types.ModuleType("mlx.core")
    mlx_core.clear_cache = lambda: None  # type: ignore[attr-defined]
    mlx_lm = types.ModuleType("mlx_lm")
    mlx_lm.generate = lambda *args, **kwargs: "ok"  # type: ignore[attr-defined]
    sample_utils = types.ModuleType("mlx_lm.sample_utils")
    sample_utils.make_sampler = lambda **kwargs: None  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "mlx", types.ModuleType("mlx"))
    monkeypatch.setitem(sys.modules, "mlx.core", mlx_core)
    monkeypatch.setitem(sys.modules, "mlx_lm", mlx_lm)
    monkeypatch.setitem(sys.modules, "mlx_lm.sample_utils", sample_utils)

    try:
        client = LLMClient(Settings(model_provider="mlx"))
        client._model = object()
        client._tokenizer = object()  # no apply_chat_template -> raw prompt path
        result = client.generate("hello")
    finally:
        LLMClient._mlx_lock = original

    assert result.text == "ok"
    assert result.used_fallback is False
    assert lock.entered == 1
