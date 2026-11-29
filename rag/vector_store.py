"""Persistent ChromaDB vector store with explicit embeddings and mismatch protection (Phase 12)."""

from pathlib import Path
from typing import Any, Iterable

import chromadb

from config.settings import settings
from rag.models import KnowledgeChunk

DEFAULT_COLLECTION_NAME = "smartbi_business_knowledge"
DEFAULT_DISTANCE_METRIC = "cosine"
DEFAULT_INDEX_VERSION = "1.0"


class VectorStoreService:
    """Wrapper around chromadb.PersistentClient enforcing explicit embeddings & idempotent upserts."""

    def __init__(
        self,
        persist_dir: Path | None = None,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        embedding_dim: int = 384,
        index_version: str = DEFAULT_INDEX_VERSION,
    ) -> None:
        """Configure persistent ChromaDB location and expected vector schema."""
        self.persist_dir = Path(persist_dir) if persist_dir else settings.chroma_persist_dir
        self.collection_name = collection_name
        self.embedding_model_name = embedding_model_name
        self.embedding_dim = int(embedding_dim)
        self.index_version = index_version
        self._client: Any | None = None

    def _get_client(self) -> Any:
        """Create/open Chroma PersistentClient cleanly without deleting existing data."""
        if self._client is None:
            self.persist_dir.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        return self._client

    def collection_exists(self) -> bool:
        """Return True if persistent storage exists and contains `self.collection_name`."""
        if not self.persist_dir.is_dir():
            return False
        client = self._get_client()
        existing_names = {c.name for c in client.list_collections()}
        return self.collection_name in existing_names

    def _validate_collection_compatibility(self, collection: Any) -> None:
        """Detect mismatched embedding model names, vector dimensions, or index versions."""
        meta = dict(collection.metadata or {})
        stored_model = meta.get("embedding_model")
        stored_dim = meta.get("embedding_dim")
        stored_ver = meta.get("index_version")
        if stored_model and stored_model != self.embedding_model_name:
            raise ValueError(
                f"Incompatible embedding model in collection {self.collection_name!r}: "
                f"stored={stored_model!r}, expected={self.embedding_model_name!r}."
            )
        if stored_dim is not None and int(stored_dim) != self.embedding_dim:
            raise ValueError(
                f"Incompatible embedding dimension in collection {self.collection_name!r}: "
                f"stored={stored_dim}, expected={self.embedding_dim}."
            )
        if stored_ver and stored_ver != self.index_version:
            raise ValueError(
                f"Incompatible index version in collection {self.collection_name!r}: "
                f"stored={stored_ver!r}, expected={self.index_version!r}."
            )

    def get_or_create_collection(self) -> Any:
        """Load existing compatible collection or create one configured with cosine distance."""
        client = self._get_client()
        existing_names = {c.name for c in client.list_collections()}
        if self.collection_name in existing_names:
            collection = client.get_collection(
                name=self.collection_name, embedding_function=None
            )
            self._validate_collection_compatibility(collection)
            return collection

        return client.create_collection(
            name=self.collection_name,
            embedding_function=None,
            metadata={
                "hnsw:space": DEFAULT_DISTANCE_METRIC,
                "embedding_model": self.embedding_model_name,
                "embedding_dim": self.embedding_dim,
                "index_version": self.index_version,
            },
        )

    def load_existing_collection(self) -> Any:
        """Load persistent collection or raise FileNotFoundError when unindexed."""
        if not self.collection_exists():
            raise FileNotFoundError(
                f"ChromaDB collection {self.collection_name!r} not found at {self.persist_dir}. "
                "Run `python scripts/build_knowledge_base.py` first."
            )
        client = self._get_client()
        collection = client.get_collection(name=self.collection_name, embedding_function=None)
        self._validate_collection_compatibility(collection)
        return collection

    def upsert_chunks(
        self,
        chunks: list[KnowledgeChunk],
        embeddings: list[list[float]],
        batch_size: int = 100,
    ) -> int:
        """Idempotently upsert chunk texts, explicit embeddings, and metadata in batches."""
        if not chunks:
            raise ValueError("Cannot upsert empty chunks list.")
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Mismatch between chunks ({len(chunks)}) and embeddings ({len(embeddings)})."
            )
        if any(len(vec) != self.embedding_dim for vec in embeddings):
            raise ValueError(
                f"All embeddings must have exact dimension {self.embedding_dim}."
            )

        collection = self.get_or_create_collection()
        valid_ids = {c.chunk_id for c in chunks}
        existing_ids = set(collection.get(include=[]).get("ids", []))
        obsolete_ids = sorted(existing_ids - valid_ids)
        if obsolete_ids:
            collection.delete(ids=obsolete_ids)

        for start in range(0, len(chunks), batch_size):
            batch_chunks = chunks[start : start + batch_size]
            batch_embs = embeddings[start : start + batch_size]
            collection.upsert(
                ids=[c.chunk_id for c in batch_chunks],
                embeddings=batch_embs,
                documents=[c.text for c in batch_chunks],
                metadatas=[c.to_chroma_metadata() for c in batch_chunks],
            )
        return int(collection.count())

    def query_by_embedding(
        self,
        query_embedding: Iterable[float],
        top_k: int = 5,
        category: str | None = None,
    ) -> dict[str, Any]:
        """Run semantic similarity query against explicit embedding vector + optional category filter."""
        vec = [float(x) for x in query_embedding]
        if len(vec) != self.embedding_dim:
            raise ValueError(
                f"Query embedding dimension {len(vec)} != expected {self.embedding_dim}."
            )
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError(f"top_k must be a positive integer, got {top_k!r}.")

        collection = self.load_existing_collection()
        total = int(collection.count())
        if total == 0:
            return {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}

        where_filter = {"category": category} if category else None
        effective_k = min(top_k, total)
        return collection.query(
            query_embeddings=[vec],
            n_results=effective_k,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

    def get_collection_stats(self) -> dict[str, Any]:
        """Inspect persisted collection count, categories, and compatibility metadata."""
        if not self.collection_exists():
            return {
                "exists": False,
                "collection_name": self.collection_name,
                "persist_dir": str(self.persist_dir),
                "count": 0,
                "categories": {},
            }
        collection = self.load_existing_collection()
        count = int(collection.count())
        metadatas = collection.get(include=["metadatas"]).get("metadatas", [])
        categories: dict[str, int] = {}
        doc_ids: set[str] = set()
        for meta in metadatas:
            if not meta:
                continue
            cat = str(meta.get("category", "unknown"))
            categories[cat] = categories.get(cat, 0) + 1
            if "document_id" in meta:
                doc_ids.add(str(meta["document_id"]))
        return {
            "exists": True,
            "collection_name": self.collection_name,
            "persist_dir": str(self.persist_dir),
            "distance_metric": (collection.metadata or {}).get("hnsw:space", DEFAULT_DISTANCE_METRIC),
            "embedding_model": (collection.metadata or {}).get("embedding_model"),
            "embedding_dim": (collection.metadata or {}).get("embedding_dim"),
            "index_version": (collection.metadata or {}).get("index_version"),
            "chunk_count": count,
            "unique_document_count": len(doc_ids),
            "categories": dict(sorted(categories.items())),
        }

    def get_document_chunks(self, document_id: str) -> list[dict[str, Any]]:
        """Retrieve all persisted chunks & metadata for a specific `document_id`."""
        collection = self.load_existing_collection()
        raw = collection.get(
            where={"document_id": document_id},
            include=["documents", "metadatas"],
        )
        ids = raw.get("ids", [])
        docs = raw.get("documents", [])
        metas = raw.get("metadatas", [])
        rows = [
            {"chunk_id": cid, "text": txt, "metadata": meta}
            for cid, txt, meta in zip(ids, docs, metas)
        ]
        return sorted(rows, key=lambda r: int(r["metadata"].get("chunk_index", 0)))
