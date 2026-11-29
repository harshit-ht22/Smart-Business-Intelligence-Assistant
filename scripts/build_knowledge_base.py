"""CLI pipeline to index the RAG business knowledge base idempotently into ChromaDB (Phase 12)."""

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag import RAGService, build_knowledge_index  # noqa: E402


def main() -> None:
    """Build knowledge index twice and assert idempotent zero-duplicate persistence."""
    print("=== PASS 1: BUILDING PERSISTENT KNOWLEDGE INDEX ===")
    summary_1 = build_knowledge_index()
    print(f"Source docs      : {summary_1['source_document_count']}")
    print(f"Valid docs       : {summary_1['valid_document_count']}")
    print(f"Skipped docs     : {len(summary_1['skipped_documents'])}")
    print(f"Total chunks     : {summary_1['total_chunks']}")
    print(
        f"Chunk sizes      : avg={summary_1['avg_chunk_words']} words / "
        f"{summary_1['avg_chunk_tokens']} tokens (max={summary_1['max_chunk_tokens']})"
    )
    print(
        f"Embedding model  : {summary_1['embedding_model']['model_name']} "
        f"(dim={summary_1['embedding_model']['embedding_dimension']}, "
        f"rev={summary_1['embedding_model']['revision']})"
    )
    print(f"Collection count : {summary_1['collection_count']}")
    print(f"Persist dir      : {summary_1['persist_dir']}")
    print(f"Duration (sec)   : {summary_1['indexing_duration_seconds']}")
    print(f"Doc categories   : {summary_1['categories']}")
    print(f"Chunk categories : {summary_1['chunk_categories']}")

    print("\n=== PASS 2: IDEMPOTENCY CHECK (RE-INDEXING SAME CORPUS) ===")
    summary_2 = build_knowledge_index()
    print(f"Collection count after 2nd run : {summary_2['collection_count']}")
    if summary_1["collection_count"] != summary_2["collection_count"]:
        raise RuntimeError(
            f"Duplicate chunks inserted on repeat indexing: "
            f"{summary_1['collection_count']} -> {summary_2['collection_count']}."
        )

    # Verify fresh persistent reload
    reloaded_svc = RAGService()
    health = reloaded_svc.check_index_health()
    print(f"Reload health check            : healthy={health['healthy']}, count={health['chunk_count']}")


if __name__ == "__main__":
    main()
