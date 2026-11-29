"""Document-level deduplicated RAG retrieval evaluation metrics (Phase 12)."""

from typing import Any, Iterable

import numpy as np

from rag.retriever import SemanticRetriever


def evaluate_query_document_metrics(
    ranked_doc_ids: list[str],
    relevant_doc_ids: set[str],
    k_values: tuple[int, ...] = (1, 3, 5),
) -> dict[str, Any]:
    """Compute Recall@K, Precision@K, Hit Rate@K, and MRR over unique ranked documents.

    Deduplicating to ordered unique `document_id`s prevents multiple chunks from the same
    document from inflating Recall@K or Precision@K.
    """
    if not relevant_doc_ids:
        raise ValueError("relevant_doc_ids must not be empty for supervised retrieval metric.")

    unique_ranked: list[str] = []
    seen: set[str] = set()
    for doc_id in ranked_doc_ids:
        if doc_id and doc_id not in seen:
            seen.add(doc_id)
            unique_ranked.append(doc_id)

    mrr = 0.0
    for idx, doc_id in enumerate(unique_ranked, start=1):
        if doc_id in relevant_doc_ids:
            mrr = 1.0 / idx
            break

    metrics: dict[str, Any] = {
        "mrr": mrr,
        "retrieved_unique_docs": unique_ranked,
    }
    n_relevant = len(relevant_doc_ids)

    for k in k_values:
        top_k_docs = unique_ranked[:k]
        hits = len(set(top_k_docs) & relevant_doc_ids)
        metrics[f"recall@{k}"] = hits / n_relevant
        metrics[f"precision@{k}"] = hits / float(k)
        metrics[f"hit_rate@{k}"] = 1.0 if hits >= 1 else 0.0

    return metrics


def run_benchmark_evaluation(
    retriever: SemanticRetriever,
    supported_questions: list[dict[str, Any]],
    unsupported_questions: list[dict[str, Any]] | None = None,
    top_k: int = 5,
) -> dict[str, Any]:
    """Run offline evaluation across predefined benchmark & insufficient-context queries."""
    per_question: list[dict[str, Any]] = []
    latencies_ms: list[float] = []

    for item in supported_questions:
        q_text = str(item["question"])
        rel_ids = set(item["relevant_document_ids"])
        # Retrieve deduplicated unique documents up to top_k so K distinct docs can fill slots
        response = retriever.retrieve(
            query=q_text,
            top_k=top_k,
            category=item.get("category_filter"),
            min_similarity=-1.0,  # Evaluate pure semantic ranking before threshold cutoff
            deduplicate_by_document=True,
        )
        # Also record thresholded sufficiency under retriever's configured min_similarity
        threshold_ok = response.top_similarity >= retriever.min_similarity
        ranked_docs = [r.document_id for r in response.results]
        q_metrics = evaluate_query_document_metrics(ranked_docs, rel_ids, k_values=(1, 3, 5))
        latencies_ms.append(response.latency_ms)

        per_question.append(
            {
                "question_id": item["question_id"],
                "topic": item.get("topic", ""),
                "question": q_text,
                "relevant_document_ids": sorted(rel_ids),
                "retrieved_document_ids": ranked_docs,
                "top_similarity": round(response.top_similarity, 4),
                "passed_threshold": threshold_ok,
                "latency_ms": round(response.latency_ms, 3),
                "recall@1": round(q_metrics["recall@1"], 4),
                "recall@3": round(q_metrics["recall@3"], 4),
                "recall@5": round(q_metrics["recall@5"], 4),
                "precision@5": round(q_metrics["precision@5"], 4),
                "hit_rate@5": round(q_metrics["hit_rate@5"], 4),
                "mrr": round(q_metrics["mrr"], 4),
            }
        )

    unsupported_results: list[dict[str, Any]] = []
    for u_item in unsupported_questions or []:
        u_q = str(u_item["question"])
        u_resp = retriever.retrieve(query=u_q, top_k=top_k)
        latencies_ms.append(u_resp.latency_ms)
        correctly_rejected = not u_resp.has_sufficient_context
        unsupported_results.append(
            {
                "question_id": u_item["question_id"],
                "question": u_q,
                "top_similarity": round(u_resp.top_similarity, 4),
                "has_sufficient_context": u_resp.has_sufficient_context,
                "correctly_rejected_as_insufficient": correctly_rejected,
                "latency_ms": round(u_resp.latency_ms, 3),
            }
        )

    n_sup = len(per_question)
    agg = {
        "n_supported_questions": n_sup,
        "n_unsupported_questions": len(unsupported_results),
        "recall@1": round(float(np.mean([r["recall@1"] for r in per_question])), 4) if n_sup else 0.0,
        "recall@3": round(float(np.mean([r["recall@3"] for r in per_question])), 4) if n_sup else 0.0,
        "recall@5": round(float(np.mean([r["recall@5"] for r in per_question])), 4) if n_sup else 0.0,
        "precision@5": round(float(np.mean([r["precision@5"] for r in per_question])), 4) if n_sup else 0.0,
        "hit_rate@5": round(float(np.mean([r["hit_rate@5"] for r in per_question])), 4) if n_sup else 0.0,
        "mrr": round(float(np.mean([r["mrr"] for r in per_question])), 4) if n_sup else 0.0,
        "unsupported_rejection_rate": (
            round(
                float(np.mean([1.0 if r["correctly_rejected_as_insufficient"] else 0.0 for r in unsupported_results])),
                4,
            )
            if unsupported_results
            else None
        ),
        "avg_latency_ms": round(float(np.mean(latencies_ms)), 3) if latencies_ms else 0.0,
        "median_latency_ms": round(float(np.median(latencies_ms)), 3) if latencies_ms else 0.0,
        "p95_latency_ms": round(float(np.percentile(latencies_ms, 95)), 3) if latencies_ms else 0.0,
    }

    return {
        "aggregate_metrics": agg,
        "per_question_results": per_question,
        "unsupported_results": unsupported_results,
    }
