"""Local RAG Knowledge Base package powered by Sentence Transformers and ChromaDB (Phase 12)."""

from rag.chunker import chunk_documents, chunk_single_document
from rag.context_builder import ContextBuilder
from rag.document_loader import (
    build_knowledge_manifest,
    load_knowledge_documents,
    load_single_document,
)
from rag.embeddings import (
    DEFAULT_EMBEDDING_DIM,
    EmbeddingService,
    canonicalize_embedding_model_name,
)
from rag.evaluation import evaluate_query_document_metrics, run_benchmark_evaluation
from rag.indexer import build_knowledge_index
from rag.models import (
    ContextPackage,
    KnowledgeChunk,
    KnowledgeDocument,
    RetrievalResponse,
    RetrievedChunk,
)
from rag.retriever import DEFAULT_MIN_SIMILARITY, DEFAULT_TOP_K, SemanticRetriever
from rag.service import RAGService
from rag.vector_store import (
    DEFAULT_COLLECTION_NAME,
    DEFAULT_DISTANCE_METRIC,
    DEFAULT_INDEX_VERSION,
    VectorStoreService,
)

__all__ = [
    "ContextBuilder",
    "ContextPackage",
    "DEFAULT_COLLECTION_NAME",
    "DEFAULT_DISTANCE_METRIC",
    "DEFAULT_EMBEDDING_DIM",
    "DEFAULT_INDEX_VERSION",
    "DEFAULT_MIN_SIMILARITY",
    "DEFAULT_TOP_K",
    "EmbeddingService",
    "KnowledgeChunk",
    "KnowledgeDocument",
    "RAGService",
    "RetrievalResponse",
    "RetrievedChunk",
    "SemanticRetriever",
    "VectorStoreService",
    "build_knowledge_index",
    "build_knowledge_manifest",
    "canonicalize_embedding_model_name",
    "chunk_documents",
    "chunk_single_document",
    "evaluate_query_document_metrics",
    "load_knowledge_documents",
    "load_single_document",
    "run_benchmark_evaluation",
]
