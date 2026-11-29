"""Structured data contracts for the Phase 12 RAG Knowledge Base."""

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class KnowledgeDocument:
    """Validated knowledge document loaded from Markdown or UTF-8 text."""

    document_id: str
    title: str
    category: str
    source_type: str
    source_path: str
    description: str
    version: str
    content: str
    content_hash: str
    kpis: tuple[str, ...] = ()
    tables: tuple[str, ...] = ()
    methods: tuple[str, ...] = ()
    limitations: str = ""

    def to_manifest_entry(self) -> dict[str, Any]:
        """Serialize traceable manifest metadata without raw body content."""
        return {
            "document_id": self.document_id,
            "title": self.title,
            "category": self.category,
            "source_type": self.source_type,
            "source_path": self.source_path,
            "description": self.description,
            "version": self.version,
            "content_hash": self.content_hash,
            "word_count": len(self.content.split()),
            "kpis": list(self.kpis),
            "tables": list(self.tables),
            "methods": list(self.methods),
            "limitations": self.limitations,
        }


@dataclass(frozen=True)
class KnowledgeChunk:
    """Single deterministic heading-aware text chunk ready for embedding and ChromaDB."""

    chunk_id: str
    document_id: str
    document_title: str
    category: str
    source_type: str
    source_path: str
    section_heading: str
    chunk_index: int
    total_chunks: int
    word_count: int
    token_count: int
    text: str
    content_hash: str

    def to_chroma_metadata(self) -> dict[str, Any]:
        """Return flat Chroma-compatible primitive metadata dictionary."""
        return {
            "document_id": self.document_id,
            "document_title": self.document_title,
            "category": self.category,
            "source_type": self.source_type,
            "source_path": self.source_path,
            "section_heading": self.section_heading,
            "chunk_index": int(self.chunk_index),
            "total_chunks": int(self.total_chunks),
            "word_count": int(self.word_count),
            "token_count": int(self.token_count),
            "content_hash": self.content_hash,
        }


@dataclass(frozen=True)
class RetrievedChunk:
    """Single ranked retrieval hit with traceable citation and cosine relevance score.

    Under ChromaDB cosine distance (`space = 'cosine'`), `cosine_distance` is `1 - cos_sim`:
    - Lower `cosine_distance` indicates a stronger semantic match (0.0 = identical direction).
    - Higher `cosine_similarity` (= `1.0 - cosine_distance`) indicates a stronger match.
    Note: Cosine similarity measures embedding geometric alignment, NOT a calibrated probability.
    """

    chunk_id: str
    document_id: str
    document_title: str
    category: str
    source_path: str
    section_heading: str
    chunk_text: str
    cosine_distance: float
    cosine_similarity: float
    rank: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize retrieved chunk to dictionary."""
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "document_title": self.document_title,
            "category": self.category,
            "source_path": self.source_path,
            "section_heading": self.section_heading,
            "chunk_text": self.chunk_text,
            "cosine_distance": round(float(self.cosine_distance), 6),
            "cosine_similarity": round(float(self.cosine_similarity), 6),
            "rank": int(self.rank),
        }


@dataclass(frozen=True)
class RetrievalResponse:
    """Complete retrieval outcome including explicit insufficient-context signaling."""

    query: str
    results: list[RetrievedChunk]
    category_filter: str | None
    has_sufficient_context: bool
    insufficient_context_reason: str | None
    latency_ms: float
    top_similarity: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize retrieval response for logging and evaluation."""
        return {
            "query": self.query,
            "category_filter": self.category_filter,
            "has_sufficient_context": self.has_sufficient_context,
            "insufficient_context_reason": self.insufficient_context_reason,
            "latency_ms": round(float(self.latency_ms), 3),
            "top_similarity": round(float(self.top_similarity), 6),
            "results": [r.to_dict() for r in self.results],
        }


@dataclass(frozen=True)
class ContextPackage:
    """Budget-enforced untrusted reference context and structured citations for future LLM prompts."""

    query: str
    context_text: str
    citations: list[dict[str, Any]] = field(default_factory=list)
    used_chunks_count: int = 0
    total_words: int = 0
    total_chars: int = 0
    truncated_by_budget: bool = False
    has_sufficient_context: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Serialize context package cleanly."""
        return {
            "query": self.query,
            "context_text": self.context_text,
            "citations": self.citations,
            "used_chunks_count": self.used_chunks_count,
            "total_words": self.total_words,
            "total_chars": self.total_chars,
            "truncated_by_budget": self.truncated_by_budget,
            "has_sufficient_context": self.has_sufficient_context,
        }
