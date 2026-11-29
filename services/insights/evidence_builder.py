"""Aggregates service outputs into provenance-separated EvidencePackage (Phase 14)."""

from typing import Any

from services.analytics.models import AnalyticsResult, KPISummary
from services.insights.models import EvidenceItem, EvidencePackage
from services.insights.router import RoutedServiceOutputs


def _scrub_pii_columns(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Strip individual customer_name fields from serialized records to avoid exposing PII."""
    cleaned: list[dict[str, Any]] = []
    for row in records:
        cleaned.append(
            {k: v for k, v in row.items() if k.lower() not in ("customer_name", "customer_id")}
        )
    return cleaned


class EvidenceBuilder:
    """Converts heterogeneous BI service outputs into an auditable EvidencePackage."""

    def build(
        self,
        routed: RoutedServiceOutputs,
        extra_context_dates: list[str] | None = None,
    ) -> EvidencePackage:
        """Package DATABASE_EVIDENCE, MODEL_ESTIMATES, RETRIEVED_KNOWLEDGE, & INVESTIGATION_EVIDENCE."""
        pkg = EvidencePackage()
        if extra_context_dates:
            for d in extra_context_dates:
                pkg.allowed_dates.add(d)
                if len(d) >= 4 and d[:4].isdigit():
                    pkg.allowed_dates.add(d[:4])

        for err in routed.errors:
            pkg.limitations.append(err)

        if routed.text_to_sql_result is not None:
            self._ingest_text_to_sql(routed.text_to_sql_result, pkg)

        if routed.analytics_outputs:
            self._ingest_analytics(routed.analytics_outputs, pkg)

        if routed.forecast_outputs:
            self._ingest_forecasting(routed.forecast_outputs, pkg)

        if routed.anomaly_outputs:
            self._ingest_anomaly(routed.anomaly_outputs, pkg)

        if routed.investigation_result is not None:
            self._ingest_investigation(routed.investigation_result, pkg)

        if routed.rag_responses:
            self._ingest_rag(routed.rag_responses, pkg)

        # Preserve strict Phase 12 & general BI limitations
        pkg.limitations.append(
            "Numeric figures under DATABASE_EVIDENCE and INVESTIGATION_EVIDENCE come strictly from read-only SQLite; MODEL_ESTIMATES are statistical/neural approximations."
        )
        return pkg

    def _register_item(self, pkg: EvidencePackage, item: EvidenceItem) -> None:
        """Store EvidenceItem, populate numeric validation index, and route to section list."""
        pkg.evidence_by_id[item.evidence_id] = item
        if isinstance(item.value, (int, float)) and not isinstance(item.value, bool):
            pkg.numeric_values_index.append(float(item.value))
        if item.period:
            for part in str(item.period).replace("..", ",").split(","):
                part_s = part.strip()
                if part_s:
                    pkg.allowed_dates.add(part_s)
                    if len(part_s) >= 4 and part_s[:4].isdigit():
                        pkg.allowed_dates.add(part_s[:4])

        entry = item.to_dict()
        if item.section == "DATABASE_EVIDENCE":
            pkg.database_evidence.append(entry)
        elif item.section == "MODEL_ESTIMATES":
            pkg.model_estimates.append(entry)
        elif item.section == "RETRIEVED_KNOWLEDGE":
            pkg.retrieved_knowledge.append(entry)
        elif item.section == "INVESTIGATION_EVIDENCE":
            pkg.investigation_evidence.append(entry)

    def _ingest_text_to_sql(self, res: Any, pkg: EvidencePackage) -> None:
        """Ingest validated TextToSQLResult rows cleanly without raw dump bloat."""
        if not getattr(res, "is_success", False):
            return
        if res.validated_sql:
            pkg.sql_references.append(
                {
                    "query_tag": "text_to_sql",
                    "row_count": res.row_count,
                    "execution_time_ms": res.sql_execution_time_ms,
                    "applied_limit": res.applied_limit,
                    "validated_sql": res.validated_sql,
                }
            )
        if res.truncated:
            pkg.limitations.append(
                f"Text-to-SQL result hit applied row limit ({res.applied_limit} rows)."
            )

        df = res.to_dataframe()
        records = _scrub_pii_columns(df.head(25).to_dict(orient="records"))
        pkg.chart_data["sql_query_results"] = records

        for idx, row in enumerate(records):
            row_label_parts = [
                f"{k}={v}" for k, v in row.items() if isinstance(v, str) and v
            ]
            label_prefix = ", ".join(row_label_parts) if row_label_parts else f"row_{idx}"
            for col, val in row.items():
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    unit = "pct" if "pct" in col.lower() or "margin" in col.lower() else (
                        "count" if any(t in col.lower() for t in ("count", "orders", "customers", "products", "qty", "quantity")) else "USD"
                    )
                    self._register_item(
                        pkg,
                        EvidenceItem(
                            evidence_id=f"sql_{idx}_{col}",
                            section="DATABASE_EVIDENCE",
                            label=f"{label_prefix} — {col}",
                            metric=col,
                            value=round(float(val), 4),
                            unit=unit,
                            source="sqlite_text_to_sql",
                            sql_reference="text_to_sql",
                        ),
                    )

    def _ingest_analytics(self, analytics_outputs: dict[str, Any], pkg: EvidencePackage) -> None:
        """Ingest KPISummary & AnalyticsResult tables safely."""
        kpi: KPISummary | None = analytics_outputs.get("overview_kpis")
        if isinstance(kpi, KPISummary):
            period_str = f"{kpi.analysis_period[0] or '2014-01-03'}..{kpi.analysis_period[1] or '2017-12-30'}"
            scalar_specs = [
                ("db_kpi_revenue", "Total Revenue", "total_revenue", round(kpi.total_revenue, 2), "USD"),
                ("db_kpi_profit", "Total Profit", "total_profit", round(kpi.total_profit, 2), "USD"),
                ("db_kpi_margin", "Profit Margin", "profit_margin_pct", round(kpi.profit_margin_pct, 2), "pct"),
                ("db_kpi_orders", "Total Distinct Orders", "total_orders", int(kpi.total_orders), "count"),
                ("db_kpi_customers", "Total Distinct Customers", "total_customers", int(kpi.total_customers), "count"),
                ("db_kpi_products", "Total Products Sold", "total_products_sold", int(kpi.total_products_sold), "count"),
                ("db_kpi_quantity", "Total Units Sold", "total_quantity", int(kpi.total_quantity), "count"),
                ("db_kpi_aov", "Average Order Value", "average_order_value", round(kpi.average_order_value, 2), "USD"),
                ("db_kpi_discount", "Average Line-Item Discount", "average_line_item_discount", round(kpi.average_line_item_discount, 4), "ratio"),
            ]
            for eid, lbl, met, val, unit in scalar_specs:
                self._register_item(
                    pkg,
                    EvidenceItem(
                        evidence_id=eid,
                        section="DATABASE_EVIDENCE",
                        label=lbl,
                        metric=met,
                        value=val,
                        unit=unit,
                        period=period_str,
                        source="analytics_service",
                    ),
                )
            if kpi.revenue_growth_pct is not None:
                self._register_item(
                    pkg,
                    EvidenceItem(
                        evidence_id="db_kpi_rev_growth",
                        section="DATABASE_EVIDENCE",
                        label="Revenue Period Growth %",
                        metric="revenue_growth_pct",
                        value=round(kpi.revenue_growth_pct, 2),
                        unit="pct",
                        period=period_str,
                        source="analytics_service",
                    ),
                )
            if kpi.profit_growth_pct is not None:
                self._register_item(
                    pkg,
                    EvidenceItem(
                        evidence_id="db_kpi_profit_growth",
                        section="DATABASE_EVIDENCE",
                        label="Profit Period Growth %",
                        metric="profit_growth_pct",
                        value=round(kpi.profit_growth_pct, 2),
                        unit="pct",
                        period=period_str,
                        source="analytics_service",
                    ),
                )

        # Ingest tabular AnalyticsResult dictionaries cleanly
        for section_name, bundle in analytics_outputs.items():
            if section_name == "overview_kpis" or not isinstance(bundle, dict):
                continue
            for table_name, res_obj in bundle.items():
                if isinstance(res_obj, AnalyticsResult):
                    if res_obj.validated_sql:
                        pkg.sql_references.append(
                            {
                                "query_tag": f"analytics_{section_name}_{table_name}",
                                "row_count": res_obj.row_count,
                                "execution_time_ms": res_obj.execution_time_ms,
                                "validated_sql": res_obj.validated_sql,
                            }
                        )
                    records = _scrub_pii_columns(res_obj.data.head(15).to_dict(orient="records"))
                    pkg.chart_data[f"{section_name}_{table_name}"] = records
                    period_str = f"{res_obj.analysis_period[0] or '2014-01-03'}..{res_obj.analysis_period[1] or '2017-12-30'}"
                    dim_cols = [c for c in ("category", "sub_category", "region", "state", "segment", "discount_tier", "product_id", "year_month", "year") if c in res_obj.columns]
                    dim_key = dim_cols[0] if dim_cols else None
                    for idx, row in enumerate(records[:10]):
                        g_id = str(row[dim_key]) if dim_key and row.get(dim_key) is not None else f"row_{idx}"
                        safe_gid = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in g_id)
                        for metric_col in ("revenue", "sales", "profit", "profit_margin_pct", "order_count", "avg_discount"):
                            if metric_col in row and isinstance(row[metric_col], (int, float)):
                                val = float(row[metric_col])
                                unit = "pct" if "margin" in metric_col else ("count" if "count" in metric_col else ("ratio" if "discount" in metric_col else "USD"))
                                self._register_item(
                                    pkg,
                                    EvidenceItem(
                                        evidence_id=f"an_{table_name}_{safe_gid}_{metric_col}",
                                        section="DATABASE_EVIDENCE",
                                        label=f"{table_name} {g_id} {metric_col}",
                                        metric=metric_col,
                                        value=round(val, 2 if unit != "ratio" else 4),
                                        unit=unit,
                                        period=period_str,
                                        dimension=table_name,
                                        group_id=g_id,
                                        source="analytics_service",
                                    ),
                                )
                elif isinstance(res_obj, dict) and table_name == "extremes":
                    pkg.chart_data["monthly_extremes"] = res_obj

    def _ingest_forecasting(self, fc_out: dict[str, Any], pkg: EvidencePackage) -> None:
        """Ingest ForecastingService predictions + Phase 10 baseline comparison honestly."""
        rec_model = fc_out.get("recommended_model", "seasonal_naive")
        forecasts = fc_out.get("forecasts", {})
        eval_metrics = fc_out.get("evaluation_metrics", {})

        pkg.model_predictions["forecasting"] = {
            "recommended_model": rec_model,
            "recommendation_rationale": fc_out.get("recommendation_rationale", ""),
            "series": {},
            "test_comparison": eval_metrics.get("rolling_one_step_comparison", []),
        }

        for model_name, fc_series in forecasts.items():
            records = fc_series.to_records()
            pkg.model_predictions["forecasting"]["series"][model_name] = records
            pkg.chart_data[f"forecast_{model_name}"] = records
            for rec in records:
                self._register_item(
                    pkg,
                    EvidenceItem(
                        evidence_id=f"fc_{model_name}_{rec['forecast_period']}",
                        section="MODEL_ESTIMATES",
                        label=f"{model_name} hypothetical forecast ({rec['forecast_period']})",
                        metric="predicted_sales",
                        value=round(float(rec["predicted_sales"]), 2),
                        unit="USD",
                        period=str(rec["forecast_period"]),
                        source=f"forecasting_{model_name}",
                        extra={
                            "is_hypothetical_projection": rec["is_hypothetical_projection"],
                            "origin_period": rec["origin_period"],
                        },
                    ),
                )
            if getattr(fc_series, "warning_message", None):
                pkg.limitations.append(fc_series.warning_message)

        for row in eval_metrics.get("rolling_one_step_comparison", []):
            mname = str(row.get("model_name", "unknown"))
            if "mae" in row:
                self._register_item(
                    pkg,
                    EvidenceItem(
                        evidence_id=f"fc_eval_{mname}_mae",
                        section="MODEL_ESTIMATES",
                        label=f"{mname} 2017 Rolling 1-Step MAE",
                        metric="mae",
                        value=round(float(row["mae"]), 2),
                        unit="USD",
                        period="2017-01..2017-12",
                        source="forecasting_evaluation",
                    ),
                )
            if "smape" in row:
                self._register_item(
                    pkg,
                    EvidenceItem(
                        evidence_id=f"fc_eval_{mname}_smape",
                        section="MODEL_ESTIMATES",
                        label=f"{mname} 2017 Rolling 1-Step sMAPE",
                        metric="smape",
                        value=round(float(row["smape"]), 2),
                        unit="pct",
                        period="2017-01..2017-12",
                        source="forecasting_evaluation",
                    ),
                )
        pkg.limitations.append(
            "Forecasts past December 2017 are hypothetical dataset projections without calibrated confidence intervals; Seasonal Naive beat LSTM on 2016 validation & 2017 test MAE ($15,467.89 vs $21,434.01)."
        )

    def _ingest_anomaly(self, anom_out: dict[str, Any], pkg: EvidencePackage) -> None:
        """Ingest AnomalyDetectionService candidates, summaries, and Phase 11 metrics."""
        summary = anom_out.get("summary")
        candidates = anom_out.get("candidates", [])
        metrics = anom_out.get("model_metrics", {})

        pkg.model_predictions["anomaly_detection"] = {
            "recommended_model": anom_out.get("recommended_model", "cnn_autoencoder"),
            "recommendation_rationale": anom_out.get("recommendation_rationale", ""),
            "summary": summary,
            "top_candidates": candidates[:10],
            "baseline_comparison_summary": anom_out.get("baseline_comparison_summary"),
        }
        pkg.chart_data["anomaly_candidates"] = candidates[:15]

        if isinstance(summary, dict) and not summary.get("empty"):
            mname = str(summary.get("model_name", "cnn_autoencoder"))
            drange = "..".join(summary.get("date_range", ["2014-01-03", "2017-12-30"]))
            self._register_item(
                pkg,
                EvidenceItem(
                    evidence_id=f"anom_count_{mname}",
                    section="MODEL_ESTIMATES",
                    label=f"Potential historical anomalies flagged ({mname})",
                    metric="n_potential_anomalies",
                    value=int(summary.get("n_potential_anomalies", 0)),
                    unit="count",
                    period=drange,
                    source="anomaly_detection",
                ),
            )
            self._register_item(
                pkg,
                EvidenceItem(
                    evidence_id=f"anom_thr_{mname}",
                    section="MODEL_ESTIMATES",
                    label=f"Frozen validation threshold ({mname})",
                    metric="threshold",
                    value=round(float(summary.get("threshold", 0.0)), 6),
                    unit="score",
                    period=drange,
                    source="anomaly_detection",
                ),
            )

        for cand in candidates[:10]:
            od = str(cand.get("order_date", ""))
            safe_od = od.replace("-", "_")
            sales_raw = cand.get("actual_sales") if cand.get("actual_sales") is not None else cand.get("sales", 0.0)
            sales_val = float(sales_raw)
            score_val = float(cand.get("anomaly_score", 0.0))
            self._register_item(
                pkg,
                EvidenceItem(
                    evidence_id=f"anom_sales_{safe_od}",
                    section="DATABASE_EVIDENCE",
                    label=f"Actual daily SQLite sales on {od}",
                    metric="sales",
                    value=round(sales_val, 2),
                    unit="USD",
                    period=od,
                    source="sqlite_daily_series",
                ),
            )
            self._register_item(
                pkg,
                EvidenceItem(
                    evidence_id=f"anom_score_{safe_od}",
                    section="MODEL_ESTIMATES",
                    label=f"Anomaly score on {od} ({cand.get('model_name')}, {cand.get('severity')})",
                    metric="anomaly_score",
                    value=round(score_val, 6),
                    unit="score",
                    period=od,
                    source=str(cand.get("model_name", "cnn_autoencoder")),
                ),
            )

        for row in metrics.get("synthetic_test_2017_single_seed", []):
            mname = str(row.get("model_name", ""))
            if "f1" in row:
                self._register_item(
                    pkg,
                    EvidenceItem(
                        evidence_id=f"anom_synth_f1_{mname}",
                        section="MODEL_ESTIMATES",
                        label=f"{mname} 2017 synthetic-injected benchmark F1",
                        metric="synthetic_f1",
                        value=round(float(row["f1"]), 4),
                        unit="score",
                        period="2017",
                        source="phase11_synthetic_eval",
                    ),
                )

        pkg.limitations.append(
            "Detected anomalies are unverified statistical candidates (not confirmed fraud/errors); Phase 11 synthetic benchmarks measure injected spikes better than drops amidst 221 zero-sales days."
        )

    def _ingest_investigation(self, inv_res: Any, pkg: EvidencePackage) -> None:
        """Ingest Phase 13 InvestigationResult with non-overlapping contributor warnings."""
        unit = "pct" if "pct" in inv_res.target_metric else ("count" if inv_res.target_metric == "quantity" else "USD")
        self._register_item(
            pkg,
            EvidenceItem(
                evidence_id="inv_target_total",
                section="INVESTIGATION_EVIDENCE",
                label=f"Target period {inv_res.target_metric} ({inv_res.target_period})",
                metric=inv_res.target_metric,
                value=round(float(inv_res.actual_value), 2),
                unit=unit,
                period=inv_res.target_period,
                source="root_cause_investigator",
            ),
        )
        self._register_item(
            pkg,
            EvidenceItem(
                evidence_id="inv_baseline_total",
                section="INVESTIGATION_EVIDENCE",
                label=f"Causal baseline {inv_res.target_metric} ({inv_res.comparison_period}, method={inv_res.baseline_metadata.get('baseline_method')})",
                metric=inv_res.target_metric,
                value=round(float(inv_res.baseline_value), 2),
                unit=unit,
                period=inv_res.comparison_period,
                source="root_cause_investigator",
            ),
        )
        self._register_item(
            pkg,
            EvidenceItem(
                evidence_id="inv_abs_diff",
                section="INVESTIGATION_EVIDENCE",
                label=f"Observed net {inv_res.target_metric} change",
                metric=f"{inv_res.target_metric}_diff",
                value=round(float(inv_res.absolute_difference), 2),
                unit=unit,
                period=inv_res.target_period,
                source="root_cause_investigator",
            ),
        )
        if inv_res.pct_difference is not None:
            self._register_item(
                pkg,
                EvidenceItem(
                    evidence_id="inv_pct_diff",
                    section="INVESTIGATION_EVIDENCE",
                    label="Percentage change vs causal baseline",
                    metric="pct_difference",
                    value=round(float(inv_res.pct_difference), 2),
                    unit="pct",
                    period=inv_res.target_period,
                    source="root_cause_investigator",
                ),
            )

        dec = inv_res.decomposition or {}
        if dec:
            self._register_item(
                pkg,
                EvidenceItem(
                    evidence_id="inv_decomp_volume",
                    section="INVESTIGATION_EVIDENCE",
                    label="Bennet decomposition: Order Volume effect",
                    metric="order_volume_contribution",
                    value=round(float(dec.get("order_volume_contribution", 0.0)), 2),
                    unit="USD",
                    period=inv_res.target_period,
                    source="bennet_decomposition",
                ),
            )
            self._register_item(
                pkg,
                EvidenceItem(
                    evidence_id="inv_decomp_aov",
                    section="INVESTIGATION_EVIDENCE",
                    label="Bennet decomposition: AOV effect",
                    metric="aov_contribution",
                    value=round(float(dec.get("aov_contribution", 0.0)), 2),
                    unit="USD",
                    period=inv_res.target_period,
                    source="bennet_decomposition",
                ),
            )

        # Preserve single-dimension contributors distinctly
        pkg.ranked_contributors = inv_res.ranked_contributors
        for dim, rows in inv_res.ranked_contributors.items():
            for row in rows[:3]:
                ev_id = str(row.get("evidence_id", f"ev_{dim}_{row.get('group_id')}"))
                self._register_item(
                    pkg,
                    EvidenceItem(
                        evidence_id=ev_id,
                        section="INVESTIGATION_EVIDENCE",
                        label=f"[{dim}] {row.get('group_label')} ({row.get('contributor_role')})",
                        metric=str(row.get("metric", inv_res.target_metric)),
                        value=round(float(row.get("contribution_abs", 0.0)), 2),
                        unit=unit,
                        period=inv_res.target_period,
                        dimension=dim,
                        group_id=str(row.get("group_id")),
                        source="root_cause_investigator",
                        extra={"target_value": row.get("target_value"), "baseline_value": row.get("baseline_value"), "contribution_pct": row.get("contribution_pct")},
                    ),
                )
                # Also index target_value & baseline_value into numeric validation index
                for k in ("target_value", "baseline_value", "contribution_pct"):
                    v = row.get(k)
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        pkg.numeric_values_index.append(round(float(v), 2))

        # Discount band findings
        for b in inv_res.discount_analysis.get("bands", []):
            safe_b = "".join(ch if ch.isalnum() else "_" for ch in str(b.get("discount_band", ""))).strip("_")
            self._register_item(
                pkg,
                EvidenceItem(
                    evidence_id=f"inv_disc_{safe_b}_margin",
                    section="INVESTIGATION_EVIDENCE",
                    label=f"Discount band '{b.get('discount_band')}' profit margin",
                    metric="profit_margin_pct",
                    value=round(float(b.get("target_margin_pct", 0.0)), 2),
                    unit="pct",
                    period=inv_res.target_period,
                    dimension="discount_band",
                    source="root_cause_investigator",
                    extra={"target_sales": b.get("target_sales"), "target_profit": b.get("target_profit")},
                ),
            )
            for k in ("target_sales", "target_profit", "baseline_margin_pct"):
                v = b.get(k)
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    pkg.numeric_values_index.append(round(float(v), 2))

        # Advisory anomaly meta attached inside Phase 13
        anom_ctx = inv_res.anomaly_context or {}
        if anom_ctx.get("applicable"):
            pkg.model_predictions["investigated_anomaly_context"] = anom_ctx
            if anom_ctx.get("anomaly_score") is not None:
                self._register_item(
                    pkg,
                    EvidenceItem(
                        evidence_id="inv_cnn_score",
                        section="MODEL_ESTIMATES",
                        label=f"Advisory anomaly detector score ({anom_ctx.get('detector_model')}, severity={anom_ctx.get('severity')})",
                        metric="anomaly_score",
                        value=round(float(anom_ctx["anomaly_score"]), 6),
                        unit="score",
                        period=str(anom_ctx.get("order_date", "")),
                        source="phase11_cnn_metadata",
                    ),
                )
            if anom_ctx.get("model_reconstructed_sales_estimate") is not None:
                self._register_item(
                    pkg,
                    EvidenceItem(
                        evidence_id="inv_cnn_estimate",
                        section="MODEL_ESTIMATES",
                        label="Advisory CNN reconstructed sales estimate (NOT a verified baseline)",
                        metric="reconstructed_sales_estimate",
                        value=round(float(anom_ctx["model_reconstructed_sales_estimate"]), 2),
                        unit="USD",
                        period=str(anom_ctx.get("order_date", "")),
                        source="phase11_cnn_metadata",
                    ),
                )

        for src in inv_res.retrieved_knowledge_sources:
            self._ingest_rag([src], pkg)
        pkg.sql_references.extend(inv_res.executed_sql_references)
        pkg.chart_data.update(inv_res.chart_tables)
        pkg.limitations.extend(inv_res.data_limitations)

    def _ingest_rag(self, hits: list[dict[str, Any]], pkg: EvidencePackage) -> None:
        """Ingest retrieved ChromaDB documents strictly under RETRIEVED_KNOWLEDGE."""
        seen = {item.get("extra", {}).get("chunk_id") for item in pkg.retrieved_knowledge}
        for hit in hits:
            chunk_id = hit.get("chunk_id")
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            doc_id = str(hit.get("document_id", "unknown_doc"))
            pkg.document_ids.add(doc_id)
            eid = f"rag_{doc_id}"
            if eid in pkg.evidence_by_id:
                eid = f"rag_{doc_id}_{len(pkg.retrieved_knowledge)}"
            snippet = str(hit.get("text", "") or hit.get("text_preview", "")).strip()
            if len(snippet) > 450:
                snippet = snippet[:447] + "..."
            self._register_item(
                pkg,
                EvidenceItem(
                    evidence_id=eid,
                    section="RETRIEVED_KNOWLEDGE",
                    label=str(hit.get("document_title", doc_id)),
                    metric="similarity_score",
                    value=round(float(hit.get("similarity_score", 0.0)), 4),
                    unit="cosine_similarity",
                    source=str(hit.get("source_path", "rag/knowledge_base")),
                    extra={
                        "document_id": doc_id,
                        "category": hit.get("category"),
                        "chunk_id": chunk_id,
                        "snippet": snippet,
                    },
                ),
            )
