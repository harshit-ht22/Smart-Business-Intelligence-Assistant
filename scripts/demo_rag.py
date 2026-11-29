"""Offline, Gemini-free 12-part RAG semantic retrieval demonstration (Phase 12)."""

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import settings  # noqa: E402
from rag import RAGService  # noqa: E402


def main() -> None:
    """Run and persist all 12 Phase 12 demonstration scenarios cleanly."""
    svc = RAGService()
    demo_queries = [
        ("1. Profit margin definition", "What is profit margin and how is it calculated?", None),
        ("2. Discount & profitability analysis", "How do discounts affect profitability?", None),
        ("3. Regional business analysis", "How should regional sales and city collisions be analyzed?", None),
        ("4. LSTM forecasting limitations", "Why can Seasonal Naive beat LSTM and what are LSTM limitations?", None),
        ("5. Seasonal Naive forecasting", "Explain Seasonal Naive forecasting baseline results.", None),
        ("6. CNN Autoencoder anomaly detection", "How does the 1D-CNN Autoencoder detect anomalies using reconstruction error?", None),
        ("7. Precision & recall interpretation", "What is precision versus recall in imbalanced anomaly detection?", None),
        ("8. Sales anomaly investigation guidelines", "How should unusual sales spikes or drops be investigated?", None),
        ("9. Category-filtered retrieval", "Which sub-categories are losing money?", "business_analytics"),
        ("10. Unrelated query (insufficient context)", "What is the Bitcoin price and weekend weather forecast?", None),
    ]

    examples_log = []
    for label, q_text, cat in demo_queries:
        resp = svc.search_knowledge(query=q_text, top_k=3, category=cat)
        print(f"\n{label}")
        print(f"   Query={q_text!r} | Category={cat} | Latency={resp.latency_ms:.2f}ms | Sufficient={resp.has_sufficient_context} | TopSim={resp.top_similarity:.4f}")
        if not resp.results:
            print(f"   Message: {resp.insufficient_context_reason}")
        for hit in resp.results:
            print(
                f"   [{hit.rank}] {hit.document_id} ({hit.document_title}) "
                f"| cos_sim={hit.cosine_similarity:.4f} | dist={hit.cosine_distance:.4f} | src={hit.source_path}"
            )
        examples_log.append({"label": label, **resp.to_dict()})

    print("\n11. PERSISTENT COLLECTION RELOADING CHECK")
    fresh_svc = RAGService()
    health = fresh_svc.check_index_health()
    print(
        f"   Reloaded collection={health['collection_name']} | chunks={health['chunk_count']} "
        f"| docs={health['unique_document_count']} | healthy={health['healthy']}"
    )

    print("\n12. CONTEXT GENERATION WITH SOURCE CITATIONS")
    ctx = fresh_svc.retrieve_context(
        "Why can high revenue coexist with low profit and how do we investigate it?",
        top_k=4,
    )
    print(f"   Used chunks={ctx.used_chunks_count}, words={ctx.total_words}, chars={ctx.total_chars}, truncated={ctx.truncated_by_budget}")
    print(f"   Citations: {[c['document_id'] for c in ctx.citations]}")
    print(f"   Context Preview:\n{ctx.context_text[:550]}...")

    out_path = settings.processed_data_dir / "rag_retrieval_examples.json"
    out_path.write_text(
        json.dumps({"examples": examples_log, "sample_context": ctx.to_dict()}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
