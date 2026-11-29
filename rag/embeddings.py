"""CPU Sentence Transformer embedding service with process caching & offline support (Phase 12)."""

import os
from pathlib import Path
import time
from typing import Any, Iterable

import numpy as np
from sentence_transformers import SentenceTransformer

from config.settings import settings

CANONICAL_MODEL_PREFIX = "sentence-transformers/"
DEFAULT_EMBEDDING_DIM = 384

_MODEL_PROCESS_CACHE: dict[tuple[str, str], SentenceTransformer] = {}


def canonicalize_embedding_model_name(model_name: str) -> str:
    """Normalize short model aliases (e.g. 'all-MiniLM-L6-v2') to canonical HuggingFace repo ID."""
    cleaned = model_name.strip()
    if not cleaned:
        raise ValueError("Embedding model name must not be empty.")
    if "/" not in cleaned and not Path(cleaned).exists():
        return f"{CANONICAL_MODEL_PREFIX}{cleaned}"
    return cleaned


def _resolve_embedding_dim(model: SentenceTransformer) -> int:
    """Resolve embedding dimension without deprecated SentenceTransformers alias warnings."""
    dim_fn = getattr(model, "get_embedding_dimension", None) or getattr(
        model, "get_sentence_embedding_dimension"
    )
    return int(dim_fn())


class EmbeddingService:
    """Reusable CPU SentenceTransformer wrapper generating normalized 384-dim vectors locally."""

    def __init__(
        self,
        model_name: str | None = None,
        device: str = "cpu",
        normalize_embeddings: bool = True,
        expected_dim: int = DEFAULT_EMBEDDING_DIM,
        local_files_only: bool | None = None,
    ) -> None:
        """Configure embedding model settings; loads lazily on first encode or warmup."""
        raw_name = model_name if model_name is not None else settings.embedding_model
        self.model_name = canonicalize_embedding_model_name(raw_name)
        if device != "cpu":
            raise ValueError(f"Only CPU execution is supported in this project, got {device!r}.")
        self.device = device
        self.normalize_embeddings = normalize_embeddings
        self.expected_dim = int(expected_dim)
        self.local_files_only = local_files_only
        self.last_load_duration_seconds: float | None = None

    def _get_model(self) -> SentenceTransformer:
        """Load or retrieve cached SentenceTransformer model using offline-first lookup."""
        cache_key = (self.model_name, self.device)
        if cache_key in _MODEL_PROCESS_CACHE:
            return _MODEL_PROCESS_CACHE[cache_key]

        start = time.perf_counter()
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        model: SentenceTransformer | None = None

        try:
            if self.local_files_only is True:
                model = SentenceTransformer(
                    self.model_name, device=self.device, local_files_only=True
                )
            elif self.local_files_only is False:
                model = SentenceTransformer(
                    self.model_name, device=self.device, local_files_only=False
                )
            else:
                # Try local offline cache first so sandbox & offline runs never hit DNS/network.
                try:
                    model = SentenceTransformer(
                        self.model_name, device=self.device, local_files_only=True
                    )
                except Exception:
                    model = SentenceTransformer(
                        self.model_name, device=self.device, local_files_only=False
                    )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load SentenceTransformer model {self.model_name!r} locally: {exc}"
            ) from exc

        self.last_load_duration_seconds = round(time.perf_counter() - start, 3)
        actual_dim = _resolve_embedding_dim(model)
        if actual_dim != self.expected_dim:
            raise ValueError(
                f"Expected embedding dimension {self.expected_dim}, got {actual_dim} for {self.model_name!r}."
            )
        _MODEL_PROCESS_CACHE[cache_key] = model
        return model

    def get_max_seq_length(self) -> int:
        """Return actual tokenizer/transformer max sequence limit (256 for all-MiniLM-L6-v2)."""
        model = self._get_model()
        return int(getattr(model, "max_seq_length", 256))

    def count_tokens(self, text: str) -> int:
        """Count true HuggingFace tokenizer wordpieces (including special tokens) for chunk safety."""
        if not text or not text.strip():
            return 0
        model = self._get_model()
        encoded = model.tokenizer(text, truncation=False, verbose=False)
        return len(encoded["input_ids"])

    def embed_text(self, text: str) -> list[float]:
        """Generate a single validated 384-dimensional embedding vector."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Input query/document text must be a non-empty string.")
        vectors = self.embed_batch([text])
        return vectors[0]

    def embed_batch(self, texts: Iterable[str], batch_size: int = 32) -> list[list[float]]:
        """Encode a non-empty sequence of strings on CPU with dimension & finiteness validation."""
        items = [str(t) for t in texts]
        if not items:
            raise ValueError("texts batch must not be empty.")
        for idx, item in enumerate(items):
            if not item.strip():
                raise ValueError(f"Empty text found at batch index {idx}.")

        model = self._get_model()
        arr = model.encode(
            items,
            batch_size=batch_size,
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        arr = np.asarray(arr, dtype=np.float32)
        if arr.ndim != 2 or arr.shape != (len(items), self.expected_dim):
            raise ValueError(
                f"Unexpected embedding matrix shape {arr.shape}, expected {(len(items), self.expected_dim)}."
            )
        if not np.isfinite(arr).all():
            raise ValueError("Generated embeddings contain NaN or infinite values.")
        return arr.tolist()

    def get_model_info(self) -> dict[str, Any]:
        """Return embedding configuration, max sequence length, and cached snapshot revision."""
        model = self._get_model()
        revision = None
        cache_dir = Path.home() / ".cache" / "huggingface" / "hub"
        repo_dir = cache_dir / f"models--{self.model_name.replace('/', '--')}"
        refs_main = repo_dir / "refs" / "main"
        if refs_main.is_file():
            revision = refs_main.read_text(encoding="utf-8").strip()

        return {
            "model_name": self.model_name,
            "device": self.device,
            "normalize_embeddings": self.normalize_embeddings,
            "embedding_dimension": _resolve_embedding_dim(model),
            "max_seq_length": int(getattr(model, "max_seq_length", 256)),
            "revision": revision,
            "load_duration_seconds": self.last_load_duration_seconds,
        }
