"""Model Performance & Benchmark Evaluation page backed strictly by frozen JSON artifacts."""

import pandas as pd
import streamlit as st

from app.charts import build_confusion_matrix_heatmap, build_grouped_bar_chart
from app.components.kpi_cards import render_kpi_cards, render_page_header
from app.formatters import fmt_currency, fmt_pct
from app.service_registry import load_all_evaluation_artifacts


def render_evaluation_page() -> None:
    """Render all Phase 7–14 frozen evaluation benchmarks without combining incompatible metrics."""
    render_page_header(
        title="Model Performance & Benchmarks",
        subtitle="Transparent, honest benchmark results loaded directly from verified project evaluation artifacts.",
        badge_text="Frozen Artifacts",
        badge_tone="info",
    )

    st.info(
        "Evaluation Integrity Rule: Offline deterministic runs, mocked/synthetic benchmarks, historical time-series backtests, "
        "and live Gemini API runs measure distinct tasks and are displayed separately rather than combined into one artificial accuracy number."
    )

    arts = load_all_evaluation_artifacts()

    sys_eval = arts.get("system_eval")
    e2e_eval = arts.get("e2e_eval")
    perf_bench = arts.get("performance_bench")
    sec_audit = arts.get("security_audit")
    with st.expander("Consolidated System Evaluation (Phase 16)", expanded=True):
        if not sys_eval:
            st.warning(
                "Consolidated Phase 16 evaluation artifact (`system_evaluation_summary.json`) not found. "
                "Run `python scripts/evaluate_system.py`."
            )
        else:
            recs = sys_eval.get("records", [])
            details = sys_eval.get("details", {})
            test_cnt = details.get("current_pytest_count")
            e2e_label = (
                f"{e2e_eval.get('passed_count', 0)}/{e2e_eval.get('total_scenarios', 0)}"
                if e2e_eval
                else "Not Run"
            )
            sec_label = (
                f"{sec_audit.get('passed_checks', 0)}/{sec_audit.get('total_checks', 0)}"
                if sec_audit
                else "Not Run"
            )
            render_kpi_cards(
                [
                    {"label": "Evaluated Components", "value": str(len(recs)), "sub": "Reported separately (no blended fake AI score)"},
                    {"label": "End-to-End Integration", "value": e2e_label, "sub": f"Pytest Suite: {test_cnt} tests" if test_cnt else "Independent UI + backend workflows"},
                    {"label": "Security & Privacy Checks", "value": sec_label, "sub": "Prototype defense-in-depth audit"},
                ],
                columns_per_row=3,
            )
            st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
            if recs:
                rec_df = pd.DataFrame(recs)[
                    [
                        "component_name",
                        "dataset_or_benchmark",
                        "sample_size",
                        "metric_name",
                        "actual_measured_value",
                        "status",
                        "source_artifact",
                    ]
                ]
                st.markdown("**Consolidated Component-Level Evaluation Matrix**")
                st.dataframe(rec_df, width='stretch', hide_index=True)

            if e2e_eval and e2e_eval.get("scenarios"):
                st.markdown("**End-to-End Integration Scenarios (Phase 16)**")
                e2e_df = pd.DataFrame(e2e_eval["scenarios"])[
                    ["scenario_id", "user_workflow", "status", "execution_duration_seconds", "evidence_correctness"]
                ]
                st.dataframe(e2e_df, width='stretch', hide_index=True)

            if perf_bench and perf_bench.get("benchmarks"):
                st.markdown("**Measured Performance Benchmarks (ms)**")
                perf_df = pd.DataFrame(perf_bench["benchmarks"])[
                    ["benchmark_name", "category", "runs", "mean_ms", "median_ms", "min_ms", "max_ms"]
                ]
                st.dataframe(perf_df, width='stretch', hide_index=True)

            st.caption(
                "Known Evaluation Limitations: Small 48-month series limits LSTM generalization vs Seasonal Naive; "
                "synthetic anomaly F1 reflects artificial perturbations only; live Gemini evaluation observed 1/8 safe fallback (ins_22); "
                "and security checks validate an academic prototype rather than production hardening."
            )

    tabs = st.tabs(
        [
            "Text-to-SQL",
            "Forecasting",
            "Anomaly Detection",
            "RAG Retrieval",
            "Root Cause Investigator",
            "Unified AI Assistant",
        ]
    )

    with tabs[0]:
        t2s = arts.get("text_to_sql")
        if not t2s:
            st.warning("Text-to-SQL evaluation artifact (`text_to_sql_eval_results.json`) not found.")
        else:
            render_kpi_cards(
                [
                    {"label": "Benchmark Questions", "value": str(t2s.get("total_gold_questions", 30))},
                    {"label": "Execution Accuracy", "value": fmt_pct(t2s.get("execution_accuracy_pct", 0.0))},
                    {"label": "Avg Gemini Latency", "value": f"{float(t2s.get('avg_gemini_latency_ms', 0.0)):.1f} ms"},
                ],
                columns_per_row=3,
            )
            st.json({k: v for k, v in t2s.items() if k != "cases"})

    with tabs[1]:
        fc = arts.get("forecasting_metrics")
        if not fc:
            st.warning("Forecasting metrics artifact (`forecasting_metrics.json`) not found.")
        else:
            roll = pd.DataFrame(fc.get("rolling_one_step_comparison", []))
            fixed = pd.DataFrame(fc.get("fixed_recursive_3m_comparison", []))
            if not roll.empty:
                st.markdown("**2017 Rolling 1-Step Test Evaluation (`n=12` unseen months)**")
                st.plotly_chart(
                    build_grouped_bar_chart(roll.sort_values("test_mae"), "model_name", [("test_mae", "Test MAE (USD)"), ("test_rmse", "Test RMSE (USD)")], "Forecasting Test Errors (Lower is Better)"),
                    width='stretch',
                )
                st.dataframe(roll, width='stretch', hide_index=True)
            if not fixed.empty:
                st.markdown("**2017 Fixed-Origin Recursive 3-Month Horizon**")
                st.dataframe(fixed, width='stretch', hide_index=True)
            st.caption("Phase 10 Conclusion: `seasonal_naive` outperformed `lstm` on both 2016 validation and 2017 test splits due to 24-month training sample size & strong Q4 lag-12 seasonality.")

    with tabs[2]:
        anom = arts.get("anomaly_metrics")
        if not anom:
            st.warning("Anomaly detection metrics artifact (`anomaly_metrics.json`) not found.")
        else:
            synth = pd.DataFrame(anom.get("synthetic_test_2017_single_seed", []))
            if not synth.empty:
                st.markdown("**2017 Synthetic-Injected Evaluation (`seed=202`, `n=364`, `29` injected perturbations)**")
                st.dataframe(synth, width='stretch', hide_index=True)
                sel_m = st.selectbox("Confusion Matrix Model", options=synth["model_name"].tolist())
                row = synth[synth["model_name"] == sel_m].iloc[0]
                st.plotly_chart(
                    build_confusion_matrix_heatmap(
                        tp=int(row["tp"]), fp=int(row["fp"]), fn=int(row["fn"]), tn=int(row["tn"]),
                        title=f"Synthetic Test Confusion Matrix ({sel_m})",
                    ),
                    width='stretch',
                )
            st.caption("Limitation: Synthetic anomaly F1 measures artificial spike/drop injections only, not real-world unlabelled fraud accuracy; drop detection remains weak.")

    with tabs[3]:
        rag = arts.get("rag_eval")
        if not rag:
            st.warning("RAG evaluation artifact (`rag_evaluation_results.json`) not found.")
        else:
            agg = rag.get("aggregate_metrics", rag)
            render_kpi_cards(
                [
                    {"label": "Recall@1", "value": f"{float(agg.get('recall@1', agg.get('recall_at_1', 0.0))):.4f}"},
                    {"label": "Recall@5", "value": f"{float(agg.get('recall@5', agg.get('recall_at_5', 0.0))):.4f}"},
                    {"label": "MRR", "value": f"{float(agg.get('mrr', 0.0)):.4f}", "sub": f"Median latency: {agg.get('median_latency_ms', 0)} ms"},
                ],
                columns_per_row=3,
            )
            st.json(agg)

    with tabs[4]:
        inv = arts.get("investigator_eval")
        if not inv:
            st.warning("Investigator evaluation artifact (`investigation_evaluation_results.json`) not found.")
        else:
            agg = inv.get("aggregate_metrics", {})
            render_kpi_cards(
                [
                    {"label": "Top-1 Contributor Hit Rate", "value": f"{float(agg.get('top1_contributor_hit_rate', 0.0)):.4f}"},
                    {"label": "Financial Reconciliation", "value": f"{float(agg.get('financial_reconciliation_pass_rate', 0.0)):.4f}"},
                    {"label": "Avg Latency / Queries", "value": f"{agg.get('avg_latency_seconds', 0)} s", "sub": f"Avg SQL queries: {agg.get('avg_query_count', 0)}"},
                ],
                columns_per_row=3,
            )
            per_sc = pd.DataFrame(inv.get("per_scenario_results", []))
            if not per_sc.empty:
                st.dataframe(per_sc[["scenario_id", "description", "expected_status", "actual_status", "validation_passed", "reconciliation_passed", "duration_seconds", "query_count"]], width='stretch', hide_index=True)

    with tabs[5]:
        off = arts.get("insights_offline_eval")
        live = arts.get("insights_live_eval")
        col_o, col_l = st.columns(2)
        with col_o:
            st.markdown("**Offline Deterministic Benchmark (`34` scenarios)**")
            if off:
                agg_o = off.get("aggregate_metrics", {})
                st.json(agg_o)
            else:
                st.warning("Offline benchmark JSON not found.")
        with col_l:
            st.markdown("**Live Gemini Benchmark (`8` scenarios, `gemini-3.5-flash-lite`)**")
            if live:
                agg_l = live.get("aggregate_metrics", {})
                st.json(agg_l)
            else:
                st.warning("Live Gemini benchmark JSON not found.")
