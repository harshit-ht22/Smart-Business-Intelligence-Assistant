"""Knowledge Explorer page backed by Phase 12 RAGService & ChromaDB."""

import pandas as pd
import streamlit as st

from app.components.kpi_cards import render_kpi_cards, render_page_header
from app.formatters import fmt_int
from app.service_registry import get_rag_service


def render_knowledge_page() -> None:
    """Render ChromaDB statistics, semantic search, similarity warnings, and document preview."""
    render_page_header(
        title="Knowledge Explorer",
        subtitle="Semantic retrieval over the local 36-document business knowledge base powered by all-MiniLM-L6-v2 and ChromaDB.",
        badge_text="Local Vector Store",
        badge_tone="info",
    )

    rag_svc = get_rag_service()
    if rag_svc is None:
        st.error("RAGService could not initialize. Ensure ChromaDB & SentenceTransformer dependencies are available.")
        return

    stats = rag_svc.get_knowledge_base_stats()
    if not stats.get("healthy"):
        st.error(f"ChromaDB index is unavailable ({stats.get('error', 'missing chunks')}). Run `python scripts/build_knowledge_base.py`.")
        return

    index_meta = stats.get("index_metadata", {})
    doc_count = index_meta.get("document_count", 36)
    chunk_count = stats.get("chunk_count", 0)
    emb_model = stats.get("embedding_model", "sentence-transformers/all-MiniLM-L6-v2")
    emb_dim = stats.get("embedding_dim", 384)
    categories = rag_svc.get_available_categories()

    render_kpi_cards(
        [
            {"label": "Knowledge Documents", "value": fmt_int(doc_count), "sub": f"Categories: {len(categories)}"},
            {"label": "Indexed Chunks", "value": fmt_int(chunk_count), "sub": "Coalesced heading-aware chunks"},
            {"label": "Embedding Model", "value": str(emb_model).split("/")[-1], "sub": f"{emb_dim}-d normalized CPU embeddings"},
        ],
        columns_per_row=3,
    )

    st.caption("Disclaimer: Cosine similarity scores reflect dense semantic proximity and are NOT calibrated truth probabilities. Retrieved knowledge is reference context only.")

    with st.form("rag_search_form"):
        c1, c2, c3 = st.columns([3, 1.5, 1])
        query = c1.text_input("Semantic Knowledge Query", value="How should excessive discounts be audited?")
        cat_filter = c2.selectbox("Category Filter", options=["All"] + categories, index=0)
        top_k = c3.slider("Top-K Results", min_value=1, max_value=10, value=5)
        search_btn = st.form_submit_button("Search Knowledge Base", type="primary")

    if not query.strip():
        st.info("Enter a KPI definition or analytical methodology question above to search.")
        return

    if search_btn or query.strip():
        resp = rag_svc.search_knowledge(
            query=query.strip(),
            top_k=int(top_k),
            category=None if cat_filter == "All" else cat_filter,
            deduplicate_by_document=True,
        )
        if not resp.has_sufficient_context or not resp.results:
            st.warning("No knowledge chunks met the similarity threshold for this query.")
            return

        rows = [
            {
                "Rank": idx + 1,
                "Document ID": r.document_id,
                "Title": r.document_title,
                "Category": r.category,
                "Similarity Score": round(r.cosine_similarity, 4),
                "Source Path": r.source_path,
            }
            for idx, r in enumerate(resp.results)
        ]
        st.dataframe(pd.DataFrame(rows), width='stretch', hide_index=True)

        for idx, hit in enumerate(resp.results, start=1):
            with st.expander(f"#{idx}: {hit.document_title} (`{hit.document_id}` | similarity={hit.cosine_similarity:.4f})", expanded=(idx == 1)):
                st.caption(f"Chunk ID: `{hit.chunk_id}` | Source: `{hit.source_path}` | Category: `{hit.category}`")
                st.markdown(hit.chunk_text)
                if st.button(f"Load Full Document ({hit.document_id})", key=f"full_doc_{hit.document_id}_{idx}"):
                    doc_bundle = rag_svc.get_document(hit.document_id)
                    if doc_bundle and doc_bundle.get("chunks"):
                        full_text = "\n\n".join(c.get("text", "") for c in doc_bundle["chunks"])
                        st.text_area("Full Indexed Document Chunks", value=full_text, height=220, key=f"ta_{hit.document_id}_{idx}")
