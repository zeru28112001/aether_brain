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
        # Remove hidden reasoning / tool blocks.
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

        # Strip ChatML/special control tokens that some local models leak.
        text = re.sub(r"<\|[^|>]{0,80}\|>", "", text)
        for marker in ("<|im_start|>", "<|im_end|>", "<|endoftext|>"):
            text = text.replace(marker, "")

        # Remove leaked role prefixes (common when control tokens are stripped).
        text = re.sub(r"(?im)^\s*(system|user|assistant|tool)\s*:\s*", "", text)
        text = re.sub(r"(?im)^\s*(system|user|assistant|tool)\s*$", "", text)
        # Handle "assistant\n..." left after token removal mid-text.
        text = re.sub(r"(?im)(?<=\n)\s*(system|user|assistant|tool)\s*(?=\n)", "", text)

        # Drop non-printable/control chars except normal whitespace.
        cleaned_chars: list[str] = []
        for ch in text:
            if ch in "\n\t\r" or ch.isprintable():
                cleaned_chars.append(ch)
        text = "".join(cleaned_chars)

        # Collapse excessive blank lines and trim.
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        return text

    def _generate_ollama(self, prompt: str, system: str | None = None, messages: list[dict[str, str]] | None = None) -> str:
        url = self.settings.ollama_base_url.rstrip("/") + "/api/generate"
        if messages:
            lines = []
            for m in messages:
                role = str(m.get("role", "user")).upper()
                lines.append(f"{role}: {m.get('content','')}")
            prompt = "\n\n".join(lines) + "\n\nASSISTANT:"
        elif system:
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

    def _generate_mlx(self, prompt: str, system: str | None = None, messages: list[dict[str, str]] | None = None) -> str:
        with self._mlx_lock:
            self._load_mlx()
            import mlx.core as mx  # type: ignore
            from mlx_lm import generate  # type: ignore
            from mlx_lm.sample_utils import make_sampler  # type: ignore

            base_system = system or (
                "You are AETHER, a local-first AI assistant. Be concise, practical, and natural. "
                "Answer only the user's request. "
                "If the user writes in Burmese (Myanmar), reply in clear, natural Burmese. "
                "If the user mixes Burmese and English, understand both and reply in natural Burmese by default, "
                "keeping English technical terms only when useful. Do not be overly formal."
            )

            def render(system_content: str) -> str:
                if not hasattr(self._tokenizer, "apply_chat_template"):
                    if messages:
                        lines = [f"{m.get('role','user').upper()}: {m.get('content','')}" for m in messages]
                        return "\n\n".join(lines) + "\n\nASSISTANT:"
                    return prompt
                chat_messages = list(messages) if messages else [
                    {"role": "user", "content": prompt},
                ]
                # Ensure a single system message at front.
                if not chat_messages or chat_messages[0].get("role") != "system":
                    chat_messages = [{"role": "system", "content": system_content}] + chat_messages
                else:
                    chat_messages[0] = {"role": "system", "content": system_content}
                return str(
                    self._tokenizer.apply_chat_template(
                        chat_messages,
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

    def generate(self, prompt: str, system: str | None = None, messages: list[dict[str, str]] | None = None) -> LLMResult:
        provider = (self.settings.model_provider or "ollama").lower()
        try:
            if provider == "ollama":
                text = self._generate_ollama(prompt, system=system, messages=messages)
            elif provider == "mlx":
                text = self._generate_mlx(prompt, system=system, messages=messages)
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
