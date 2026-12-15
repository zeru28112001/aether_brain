from __future__ import annotations

import re
import threading
from dataclasses import dataclass

import httpx

from app.core.config import Settings


@dataclass
class LLMResult:
    text: str
    model_id: str
    used_fallback: bool = False


class LLMClient:
    """Local-first LLM client.

    Default provider is MLX-LM (Apple Silicon/local fine-tuning path).
    Ollama is supported as an optional fallback provider.
    """

    # MLX models share one Metal command queue. Concurrent inference aborts the
    # process with "Completed handler provided after commit call", so every MLX
    # call must be serialized process-wide.
    _mlx_lock = threading.RLock()

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._model = None
        self._tokenizer = None
        self._load_error: str | None = None

    @staticmethod
    def _clean_generation(text: str) -> str:
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
        for marker in (
            "<think>",
            "</think>",
            "<tool_call>",
            "</tool_call>",
            "<tool_response>",
            "</tool_response>",
        ):
            text = text.replace(marker, "")
        return text.strip()

    def _generate_ollama(self, prompt: str, system: str | None = None) -> str:
        url = self.settings.ollama_base_url.rstrip("/") + "/api/generate"
        if system:
            prompt = f"{system}\n\n{prompt}"
        payload = {
            "model": self.settings.model_id,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": self.settings.model_temperature,
                "num_predict": self.settings.model_max_tokens,
            },
        }
        with httpx.Client(timeout=120.0) as client:
            resp = client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
        return str(data.get("response", "")).strip()

    def _load_mlx(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return
        from mlx_lm import load  # type: ignore

        adapter_path = (self.settings.lora_adapter_path or "").strip()
        if adapter_path:
            self._model, self._tokenizer = load(self.settings.model_id, adapter_path=adapter_path)
        else:
            self._model, self._tokenizer = load(self.settings.model_id)

    def _generate_mlx(self, prompt: str, system: str | None = None) -> str:
        with self._mlx_lock:
            self._load_mlx()
            import mlx.core as mx  # type: ignore
            from mlx_lm import generate  # type: ignore
            from mlx_lm.sample_utils import make_sampler  # type: ignore

            base_system = system or (
                "You are AETHER, a local-first AI assistant. Be concise and practical. "
                "Answer only the user's request. "
                "If the user writes in Burmese (Myanmar), reply in clear, natural Burmese."
            )

            def render(system_content: str) -> str:
                if not hasattr(self._tokenizer, "apply_chat_template"):
                    return prompt
                messages = [
                    {"role": "system", "content": system_content},
                    {"role": "user", "content": prompt},
                ]
                return str(
                    self._tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )

            sampler = make_sampler(temp=self.settings.model_temperature)
            try:
                text = generate(
                    self._model,
                    self._tokenizer,
                    prompt=render(base_system),
                    max_tokens=self.settings.model_max_tokens,
                    sampler=sampler,
                    verbose=False,
                )
                cleaned = self._clean_generation(str(text))
                if not cleaned:
                    retry_system = (
                        base_system
                        + "\nDo not output reasoning or special tags. Give the final answer now."
                    )
                    text = generate(
                        self._model,
                        self._tokenizer,
                        prompt=render(retry_system),
                        max_tokens=self.settings.model_max_tokens,
                        sampler=sampler,
                        verbose=False,
                    )
                    cleaned = self._clean_generation(str(text))
                return cleaned
            finally:
                # Release GPU evaluation cache so the next request starts clean.
                mx.clear_cache()

    def generate(self, prompt: str, system: str | None = None) -> LLMResult:
        provider = (self.settings.model_provider or "ollama").lower()
        try:
            if provider == "ollama":
                text = self._generate_ollama(prompt, system=system)
            elif provider == "mlx":
                text = self._generate_mlx(prompt, system=system)
            else:
                raise ValueError(f"Unsupported model_provider: {provider}")
            return LLMResult(text=text, model_id=self.settings.model_id)
        except Exception as e:
            self._load_error = f"{type(e).__name__}: {e}"
            return LLMResult(
                text=f"[LLM fallback] Local model unavailable. Reason: {self._load_error}",
                model_id=self.settings.model_id,
                used_fallback=True,
            )
