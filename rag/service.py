"""Unified RAGService facade for CLI, Phase 13 Investigator, Phase 14 Insights, & Dashboard (Phase 12)."""

import json
from pathlib import Path
from typing import Any

from config.settings import settings
from rag.context_builder import ContextBuilder
from rag.embeddings import EmbeddingService
from rag.models import ContextPackage, RetrievalResponse
from rag.retriever import SemanticRetriever
from rag.vector_store import VectorStoreService


class RAGService:
    """Offline, Gemini-independent RAG facade backed by ChromaDB and Sentence Transformers."""

    def __init__(
        self,
        persist_dir: Path | None = None,
        knowledge_dir: Path | None = None,
        processed_dir: Path | None = None,
        embedding_model: str | None = None,
        min_similarity: float = 0.25,
    ) -> None:
        """Initialize persistent vector store, CPU embedder, retriever, and context builder."""
        self.persist_dir = Path(persist_dir) if persist_dir else settings.chroma_persist_dir
        self.knowledge_dir = Path(knowledge_dir) if knowledge_dir else settings.rag_dir / "knowledge_base"
        self.processed_dir = Path(processed_dir) if processed_dir else settings.processed_data_dir
        self.manifest_path = settings.rag_dir / "knowledge_manifest.json"
        self.index_meta_path = self.processed_dir / "rag_index_metadata.json"
        self.eval_results_path = self.processed_dir / "rag_evaluation_results.json"

        self.embedder = EmbeddingService(model_name=embedding_model)
        self.vector_store = VectorStoreService(
            persist_dir=self.persist_dir,
            embedding_model_name=self.embedder.model_name,
            embedding_dim=self.embedder.expected_dim,
        )
        self.retriever = SemanticRetriever(
            embedding_service=self.embedder,
            vector_store=self.vector_store,
            min_similarity=min_similarity,
        )
        self.context_builder = ContextBuilder()

    def check_index_health(self) -> dict[str, Any]:
        """Inspect ChromaDB collection readiness and embedding compatibility safely."""
        try:
            stats = self.vector_store.get_collection_stats()
            healthy = bool(stats.get("exists") and stats.get("chunk_count", 0) > 0)
            return {
                "healthy": healthy,
                **stats,
            }
        except Exception as exc:
            return {
                "healthy": False,
                "exists": False,
                "persist_dir": str(self.persist_dir),
                "error": str(exc),
            }

    def get_knowledge_base_stats(self) -> dict[str, Any]:
        """Return index statistics merged with saved indexing metadata if present."""
        stats = self.check_index_health()
        if self.index_meta_path.is_file():
            saved = json.loads(self.index_meta_path.read_text(encoding="utf-8"))
            stats["index_metadata"] = saved
        return stats

    def get_available_categories(self) -> list[str]:
        """Return sorted list of indexed document categories."""
        stats = self.vector_store.get_collection_stats()
        return sorted(stats.get("categories", {}).keys())

    def search_knowledge(
        self,
        query: str,
        top_k: int = 5,
        category: str | None = None,
        min_similarity: float | None = None,
        deduplicate_by_document: bool = False,
    ) -> RetrievalResponse:
        """Perform local semantic retrieval with optional category metadata filtering."""
        return self.retriever.retrieve(
            query=query,
            top_k=top_k,
            category=category,
            min_similarity=min_similarity,
            deduplicate_by_document=deduplicate_by_document,
        )

    def retrieve_context(
        self,
        query: str,
        top_k: int = 5,
        category: str | None = None,
        max_chars: int | None = None,
        max_words: int | None = None,
    ) -> ContextPackage:
        """Retrieve ranked knowledge and package untrusted context with source citations."""
        retrieval = self.search_knowledge(query=query, top_k=top_k, category=category)
        builder = (
            ContextBuilder(
                max_chars=max_chars or self.context_builder.max_chars,
                max_words=max_words or self.context_builder.max_words,
            )
            if (max_chars is not None or max_words is not None)
            else self.context_builder
        )
        return builder.build_context(retrieval)

    def get_document(self, document_id: str) -> dict[str, Any] | None:
        """Retrieve document metadata and ordered chunks for a specific `document_id`."""
        manifest_entry = None
        if self.manifest_path.is_file():
            manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            for item in manifest.get("documents", []):
                if item.get("document_id") == document_id:
                    manifest_entry = item
                    break

        chunks: list[dict[str, Any]] = []
        if self.vector_store.collection_exists():
            chunks = self.vector_store.get_document_chunks(document_id)

        if manifest_entry is None and not chunks:
            return None

        return {
            "document_id": document_id,
            "manifest": manifest_entry,
            "chunks": chunks,
        }

    def get_retrieval_metrics(self) -> dict[str, Any]:
        """Return saved offline RAG evaluation benchmark results if generated."""
        if not self.eval_results_path.is_file():
            return {}
        return json.loads(self.eval_results_path.read_text(encoding="utf-8"))
