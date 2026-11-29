"""Offline RAG retrieval benchmark evaluation runner (Phase 12)."""

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import settings  # noqa: E402
from rag import RAGService, run_benchmark_evaluation  # noqa: E402


def main() -> None:
    """Evaluate predefined retrieval benchmark with document-level deduplication."""
    q_path = settings.processed_data_dir / "rag_evaluation_questions.json"
    out_path = settings.processed_data_dir / "rag_evaluation_results.json"

    benchmark = json.loads(q_path.read_text(encoding="utf-8"))
    svc = RAGService()
    health = svc.check_index_health()
    if not health.get("healthy"):
        raise RuntimeError(
            f"Knowledge index is not ready: {health}. Run `python scripts/build_knowledge_base.py` first."
        )

    results = run_benchmark_evaluation(
        retriever=svc.retriever,
        supported_questions=benchmark["supported_questions"],
        unsupported_questions=benchmark["unsupported_questions"],
        top_k=5,
    )
    payload = {
        "benchmark_version": benchmark["benchmark_version"],
        "ranking_methodology": (
            "Deduplicated to unique document_id rankings (highest rank per document) before "
            "computing Recall@K, Precision@K, Hit Rate@K, and MRR so multi-chunk documents cannot inflate scores."
        ),
        "threshold_configured": svc.retriever.min_similarity,
        **results,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    agg = payload["aggregate_metrics"]
    print("=== PHASE 12 RAG RETRIEVAL EVALUATION SUMMARY ===")
    print(f"Supported questions   : {agg['n_supported_questions']}")
    print(f"Unsupported questions : {agg['n_unsupported_questions']} (rejection rate={agg['unsupported_rejection_rate']})")
    print(f"Recall@1              : {agg['recall@1']:.4f}")
    print(f"Recall@3              : {agg['recall@3']:.4f}")
    print(f"Recall@5              : {agg['recall@5']:.4f}")
    print(f"Precision@5           : {agg['precision@5']:.4f}")
    print(f"Hit Rate@5            : {agg['hit_rate@5']:.4f}")
    print(f"MRR                   : {agg['mrr']:.4f}")
    print(
        f"Latency (ms)          : avg={agg['avg_latency_ms']:.2f} | "
        f"median={agg['median_latency_ms']:.2f} | p95={agg['p95_latency_ms']:.2f}"
    )

    weak = [r for r in payload["per_question_results"] if r["recall@5"] < 1.0]
    print(f"\nPartial/Weak Retrievals (Recall@5 < 1.0): {len(weak)}")
    for item in weak:
        print(
            f"  - {item['question_id']}: Recall@5={item['recall@5']} "
            f"expected={item['relevant_document_ids']} got={item['retrieved_document_ids']}"
        )


if __name__ == "__main__":
    main()
