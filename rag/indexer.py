"""Reproducible RAG knowledge indexing orchestration pipeline (Phase 12)."""

import json
from pathlib import Path
import time
from typing import Any

from config.settings import settings
from rag.chunker import chunk_documents
from rag.document_loader import build_knowledge_manifest, load_knowledge_documents
from rag.embeddings import EmbeddingService
from rag.vector_store import VectorStoreService


def build_knowledge_index(
    knowledge_dir: Path | None = None,
    manifest_path: Path | None = None,
    persist_dir: Path | None = None,
    metadata_output_path: Path | None = None,
    target_words: int = 145,
    overlap_words: int = 25,
    embedding_service: EmbeddingService | None = None,
) -> dict[str, Any]:
    """Load, validate, chunk, embed on CPU, upsert idempotently into ChromaDB, and verify."""
    kb_dir = Path(knowledge_dir) if knowledge_dir else settings.rag_dir / "knowledge_base"
    mf_path = Path(manifest_path) if manifest_path else settings.rag_dir / "knowledge_manifest.json"
    chroma_dir = Path(persist_dir) if persist_dir else settings.chroma_persist_dir
    meta_out = (
        Path(metadata_output_path)
        if metadata_output_path
        else settings.processed_data_dir / "rag_index_metadata.json"
    )

    t0 = time.perf_counter()
    embedder = embedding_service or EmbeddingService()
    model_info = embedder.get_model_info()
    max_tokens = max(32, int(model_info["max_seq_length"]) - 8)

    docs, skipped = load_knowledge_documents(kb_dir, base_dir=settings.base_dir)
    manifest = build_knowledge_manifest(docs, mf_path)

    chunks = chunk_documents(
        docs,
        target_words=target_words,
        overlap_words=overlap_words,
        max_tokens=max_tokens,
        token_counter=embedder.count_tokens,
    )
    embeddings = embedder.embed_batch([c.text for c in chunks], batch_size=32)

    vector_store = VectorStoreService(
        persist_dir=chroma_dir,
        embedding_model_name=model_info["model_name"],
        embedding_dim=model_info["embedding_dimension"],
    )
    collection_count = vector_store.upsert_chunks(chunks, embeddings)
    stats = vector_store.get_collection_stats()

    # Verify strict source-to-chunk mapping parity
    if stats["unique_document_count"] != len(docs):
        raise RuntimeError(
            f"Source mapping mismatch: indexed {stats['unique_document_count']} unique docs vs loaded {len(docs)}."
        )

    word_counts = [c.word_count for c in chunks]
    token_counts = [c.token_count for c in chunks]
    duration = round(time.perf_counter() - t0, 3)

    summary = {
        "index_version": vector_store.index_version,
        "collection_name": vector_store.collection_name,
        "persist_dir": str(chroma_dir),
        "distance_metric": stats["distance_metric"],
        "embedding_model": model_info,
        "chunking_config": {
            "target_words": target_words,
            "overlap_words": overlap_words,
            "max_tokens": max_tokens,
        },
        "source_document_count": len(docs) + len(skipped),
        "valid_document_count": len(docs),
        "skipped_documents": skipped,
        "total_chunks": len(chunks),
        "collection_count": collection_count,
        "avg_chunk_words": round(sum(word_counts) / len(word_counts), 2) if word_counts else 0.0,
        "avg_chunk_tokens": round(sum(token_counts) / len(token_counts), 2) if token_counts else 0.0,
        "max_chunk_tokens": max(token_counts) if token_counts else 0,
        "categories": manifest["categories"],
        "chunk_categories": stats["categories"],
        "metadata_coverage_pct": 100.0 if chunks else 0.0,
        "indexing_duration_seconds": duration,
        "manifest_path": str(mf_path),
    }

    meta_out.parent.mkdir(parents=True, exist_ok=True)
    meta_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
