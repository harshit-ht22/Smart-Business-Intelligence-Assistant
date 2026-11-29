"""Semantic cosine-similarity retriever over ChromaDB (Phase 12)."""

import time

from rag.embeddings import EmbeddingService
from rag.models import RetrievalResponse, RetrievedChunk
from rag.vector_store import VectorStoreService

DEFAULT_TOP_K = 5
DEFAULT_MIN_SIMILARITY = 0.25


class SemanticRetriever:
    """Retrieves ranked, deduplicated business knowledge chunks without LLM calls."""

    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: VectorStoreService,
        default_top_k: int = DEFAULT_TOP_K,
        min_similarity: float = DEFAULT_MIN_SIMILARITY,
    ) -> None:
        """Initialize retriever with matching EmbeddingService and VectorStoreService."""
        if isinstance(default_top_k, bool) or default_top_k <= 0:
            raise ValueError(f"default_top_k must be positive, got {default_top_k!r}.")
        if not (-1.0 <= min_similarity <= 1.0):
            raise ValueError(f"min_similarity must be in [-1.0, 1.0], got {min_similarity}.")
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.default_top_k = default_top_k
        self.min_similarity = float(min_similarity)

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        category: str | None = None,
        min_similarity: float | None = None,
        deduplicate_by_document: bool = False,
    ) -> RetrievalResponse:
        """Embed user query locally on CPU and fetch Top-K ranked chunks from ChromaDB."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Search query must be a non-empty string.")
        k = top_k if top_k is not None else self.default_top_k
        if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
            raise ValueError(f"top_k must be a positive integer, got {k!r}.")

        threshold = float(min_similarity if min_similarity is not None else self.min_similarity)
        start = time.perf_counter()

        query_vec = self.embedding_service.embed_text(query.strip())
        fetch_k = k * 3 if deduplicate_by_document else max(k + 2, k)
        raw = self.vector_store.query_by_embedding(
            query_embedding=query_vec, top_k=fetch_k, category=category
        )
        latency_ms = (time.perf_counter() - start) * 1000.0

        ids = (raw.get("ids") or [[]])[0]
        docs = (raw.get("documents") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        distances = (raw.get("distances") or [[]])[0]

        if not ids:
            return RetrievalResponse(
                query=query.strip(),
                results=[],
                category_filter=category,
                has_sufficient_context=False,
                insufficient_context_reason=(
                    f"No indexed chunks matched category={category!r}."
                    if category
                    else "Knowledge collection returned zero candidates."
                ),
                latency_ms=latency_ms,
                top_similarity=0.0,
            )

        candidates: list[RetrievedChunk] = []
        seen_hashes: set[str] = set()
        seen_docs: set[str] = set()
        highest_sim = -1.0

        for cid, txt, meta, dist in zip(ids, docs, metas, distances):
            meta_dict = dict(meta or {})
            doc_id = str(meta_dict.get("document_id", ""))
            content_hash = str(meta_dict.get("content_hash", txt))
            cos_dist = float(dist)
            cos_sim = 1.0 - cos_dist
            if cos_sim > highest_sim:
                highest_sim = cos_sim

            if content_hash in seen_hashes:
                continue
            if deduplicate_by_document and doc_id in seen_docs:
                continue

            seen_hashes.add(content_hash)
            seen_docs.add(doc_id)
            candidates.append(
                RetrievedChunk(
                    chunk_id=str(cid),
                    document_id=doc_id,
                    document_title=str(meta_dict.get("document_title", "")),
                    category=str(meta_dict.get("category", "")),
                    source_path=str(meta_dict.get("source_path", "")),
                    section_heading=str(meta_dict.get("section_heading", "")),
                    chunk_text=str(txt),
                    cosine_distance=cos_dist,
                    cosine_similarity=cos_sim,
                    rank=len(candidates) + 1,
                )
            )
            if len(candidates) >= k:
                break

        if highest_sim < threshold:
            return RetrievalResponse(
                query=query.strip(),
                results=[],
                category_filter=category,
                has_sufficient_context=False,
                insufficient_context_reason=(
                    f"Top cosine similarity ({highest_sim:.4f}) fell below configured "
                    f"relevance threshold ({threshold:.2f}); refusing to fabricate context."
                ),
                latency_ms=latency_ms,
                top_similarity=highest_sim,
            )

        filtered = [c for c in candidates if c.cosine_similarity >= threshold]
        for idx, item in enumerate(filtered, start=1):
            # Rebuild rank cleanly 1..len(filtered) after threshold filtering
            filtered[idx - 1] = RetrievedChunk(
                chunk_id=item.chunk_id,
                document_id=item.document_id,
                document_title=item.document_title,
                category=item.category,
                source_path=item.source_path,
                section_heading=item.section_heading,
                chunk_text=item.chunk_text,
                cosine_distance=item.cosine_distance,
                cosine_similarity=item.cosine_similarity,
                rank=idx,
            )

        return RetrievalResponse(
            query=query.strip(),
            results=filtered,
            category_filter=category,
            has_sufficient_context=bool(filtered),
            insufficient_context_reason=None,
            latency_ms=latency_ms,
            top_similarity=highest_sim,
        )
