from __future__ import annotations

import hashlib
import importlib.util
import math
import re
from dataclasses import dataclass
from typing import Any, Optional


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def l2_normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0:
        return vector
    return [v / norm for v in vector]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    return float(sum(x * y for x, y in zip(a, b)))


def hash_embed(text: str, dim: int = 256) -> list[float]:
    """Dependency-free local embedding via signed feature hashing.

    Features: word unigrams, word bigrams, and character 4-grams.
    This is not a neural embedding, but it gives useful lexical/semantic-ish
    overlap for local memory without an API key or model download.
    """
    dim = max(32, int(dim))
    normalized = normalize_text(text)
    if not normalized:
        return [0.0] * dim

    words = [w for w in re.split(r"\W+", normalized) if w]
    features: list[str] = list(words)
    features.extend(f"{a}_{b}" for a, b in zip(words, words[1:]))
    compact = normalized.replace(" ", "")
    features.extend(compact[i : i + 4] for i in range(max(0, len(compact) - 3)))

    vector = [0.0] * dim
    for feature in features:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        index = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vector[index] += sign
    return l2_normalize(vector)


@dataclass
class EmbeddingInfo:
    provider: str
    dim: int
    last_error: Optional[str] = None


class EmbeddingProvider:
    """Local embedding provider with graceful fallback.

    `auto` prefers sentence-transformers when already installed, otherwise uses
    the built-in hash embedder. No network/API key is required for the default.
    """

    def __init__(
        self,
        provider: str = "auto",
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        dim: int = 256,
        enabled: bool = True,
    ) -> None:
        self.requested = (provider or "auto").lower()
        self.model_name = model_name
        self.default_dim = max(32, int(dim))
        self.enabled = enabled
        self._model: Any = None
        self.provider = "disabled"
        self.dim = self.default_dim
        self.last_error: Optional[str] = None
        self._init()

    def _init(self) -> None:
        if not self.enabled or self.requested == "disabled":
            return
        if self.requested in {"auto", "sentence-transformers"}:
            if importlib.util.find_spec("sentence_transformers") is not None:
                try:
                    from sentence_transformers import SentenceTransformer  # type: ignore

                    self._model = SentenceTransformer(self.model_name)
                    self.provider = "sentence-transformers"
                    self.dim = int(self._model.get_sentence_embedding_dimension() or self.default_dim)
                    return
                except Exception as e:
                    self.last_error = f"{type(e).__name__}: {e}"
                    if self.requested == "sentence-transformers":
                        self.provider = "hash"
                        self.dim = self.default_dim
                        return
            elif self.requested == "sentence-transformers":
                self.last_error = "sentence-transformers is not installed"
                self.provider = "hash"
                self.dim = self.default_dim
                return
        self.provider = "hash"
        self.dim = self.default_dim

    def info(self) -> EmbeddingInfo:
        return EmbeddingInfo(provider=self.provider, dim=self.dim, last_error=self.last_error)

    def embed(self, text: str) -> list[float]:
        if not self.enabled or self.provider == "disabled":
            return []
        if not text.strip():
            return []
        if self.provider == "sentence-transformers" and self._model is not None:
            try:
                vector = self._model.encode(text, normalize_embeddings=True)
                return [float(v) for v in vector]
            except Exception as e:
                self.last_error = f"{type(e).__name__}: {e}"
                return hash_embed(text, self.dim)
        return hash_embed(text, self.dim)
