"""Unified RootCauseInvestigatorService orchestrating planner, SQL drilldowns, anomaly, & RAG (Phase 13)."""

from pathlib import Path
import time
from typing import Any

import pandas as pd

from config.settings import settings
from database.db_service import DatabaseService, QueryTimeoutError, SQLValidationError
from rag import RAGService
from services.analytics.filters import AnalyticsFilters
from services.analytics.service import AnalyticsService
from services.anomaly_detection import AnomalyDetectionService
from services.investigator.baseline import build_baseline_summary
from services.investigator.contribution import (
    compare_ratio_metric_by_group,
    compute_additive_contributions,
    decompose_revenue_orders_aov,
    summarize_discount_profitability,
)
from services.investigator.drilldown import DrillDownService
from services.investigator.evidence import EvidenceValidator
from services.investigator.models import (
    ADDITIVE_METRICS,
    INVESTIGATION_TYPES,
    EvidenceRecord,
    InvestigationPlan,
    InvestigationRequest,
    InvestigationResult,
)
from services.investigator.planner import (
    DEFAULT_DATASET_END,
    DEFAULT_DATASET_START,
    InvestigationPlanner,
)
from services.investigator.ranking import rank_dimension_contributors


class RootCauseInvestigatorService:
    """Offline, Gemini-independent Root Cause Investigator backed by read-only SQLite + RAG."""

    def __init__(
        self,
        db_service: DatabaseService | None = None,
        analytics_service: AnalyticsService | None = None,
        anomaly_service: AnomalyDetectionService | None = None,
        rag_service: RAGService | None = None,
        processed_dir: Path | None = None,
    ) -> None:
        self.db = db_service or DatabaseService()
        self.analytics = analytics_service or AnalyticsService(self.db)
        self.anomaly_service = anomaly_service
        self.rag_service = rag_service
        self.processed_dir = Path(processed_dir) if processed_dir else settings.processed_data_dir

        bounds = self._resolve_dataset_bounds()
        self.planner = InvestigationPlanner(
            dataset_min_date=bounds[0], dataset_max_date=bounds[1]
        )
        self.drilldown = DrillDownService(self.db)
        self.validator = EvidenceValidator(self.analytics)

    def _resolve_dataset_bounds(self) -> tuple[str, str]:
        """Read actual min/max order_date from SQLite safely (fallback to verified defaults)."""
        try:
            res = self.db.execute_query("SELECT MIN(order_date), MAX(order_date) FROM orders")
            if res.rows and res.rows[0][0] and res.rows[0][1]:
                return str(res.rows[0][0]), str(res.rows[0][1])
        except Exception:
            pass
        return DEFAULT_DATASET_START, DEFAULT_DATASET_END

    def get_supported_investigation_types(self) -> tuple[str, ...]:
        """Return all 10 supported root-cause investigation workflows."""
        return INVESTIGATION_TYPES

    def create_investigation_plan(self, request: InvestigationRequest) -> InvestigationPlan:
        """Validate inputs and produce an auditable investigation plan."""
        return self.planner.create_plan(request)

    def _fetch_anomaly_context(
        self,
        plan: InvestigationPlan,
        request: InvestigationRequest,
        actual_sales: float,
    ) -> dict[str, Any]:
        """Retrieve Phase 11 anomaly detector metadata without treating model output as expected baseline."""
        target_day = request.anomaly_date or plan.target_start_date
        if plan.target_start_date != plan.target_end_date:
            return {"applicable": False, "note": "Multi-day range investigation (no single-day anomaly lookup)."}

        # First inspect saved Phase 11 historical candidate table (deduplicated by date+model)
        candidates_path = self.processed_dir / "historical_anomaly_candidates.csv"
        if candidates_path.is_file():
            try:
                cdf = pd.read_csv(candidates_path)
                cdf = cdf.drop_duplicates(subset=["order_date", "model_name"])
                hits = cdf[cdf["order_date"].astype(str) == target_day]
                if not hits.empty:
                    preferred = (
                        hits[hits["model_name"] == request.anomaly_model]
                        if request.anomaly_model
                        else hits
                    )
                    row = preferred.iloc[0] if not preferred.empty else hits.iloc[0]
                    recon_val = row.get("reconstructed_sales")
                    return {
                        "applicable": True,
                        "order_date": target_day,
                        "detector_model": str(row["model_name"]),
                        "anomaly_score": round(float(row["anomaly_score"]), 6),
                        "threshold": round(float(row["threshold"]), 6),
                        "severity": str(row["severity"]),
                        "direction": str(row["direction"]),
                        "model_reconstructed_sales_estimate": (
                            round(float(recon_val), 2) if pd.notna(recon_val) else None
                        ),
                        "actual_sqlite_sales": round(actual_sales, 2),
                        "is_model_estimate": True,
                        "status_note": (
                            "Potential historical anomaly requiring SQL verification (unconfirmed); "
                            "CNN reconstruction is a neural estimate, NOT a verified sales baseline."
                        ),
                    }
            except Exception as exc:
                return {"applicable": False, "error": f"Candidate lookup failed: {exc}"}

        # Fallback: score dynamically using AnomalyDetectionService if provided or available
        if self.anomaly_service is not None:
            try:
                model_to_use = request.anomaly_model
                scored = self.anomaly_service.detect_anomalies(
                    model_name=model_to_use, start_date=target_day, end_date=target_day
                )
                if not scored.empty:
                    r = scored.iloc[0]
                    return {
                        "applicable": True,
                        "order_date": target_day,
                        "detector_model": str(r["model_name"]),
                        "anomaly_score": round(float(r["anomaly_score"]), 6),
                        "threshold": round(float(r["threshold"]), 6),
                        "severity": str(r["severity"]),
                        "direction": str(r["direction"]),
                        "model_reconstructed_sales_estimate": (
                            round(float(r["reconstructed_sales"]), 2)
                            if r.get("reconstructed_sales") is not None
                            else None
                        ),
                        "actual_sqlite_sales": round(actual_sales, 2),
                        "is_model_estimate": True,
                        "status_note": "Potential anomaly scored on historical series; model output is not verified ground truth.",
                    }
            except FileNotFoundError as exc:
                return {"applicable": False, "missing_artifact_note": str(exc)}
            except Exception as exc:
                return {"applicable": False, "error": str(exc)}

        return {
            "applicable": False,
            "order_date": target_day,
            "note": "Date not flagged in saved historical candidates or anomaly service unavailable.",
        }

    def _fetch_rag_knowledge(
        self,
        plan: InvestigationPlan,
        limitations: list[str],
    ) -> list[dict[str, Any]]:
        """Retrieve supporting investigation procedures cleanly without replacing SQL evidence."""
        svc = self.rag_service
        if svc is None:
            try:
                svc = RAGService()
            except Exception as exc:
                limitations.append(f"RAG knowledge service unavailable: {exc}")
                return []

        health = svc.check_index_health()
        if not health.get("healthy"):
            limitations.append(
                f"RAG index unavailable ({health.get('error', 'not indexed')}); continuing with SQL evidence only."
            )
            return []

        seen_chunks: set[str] = set()
        sources: list[dict[str, Any]] = []
        for q_text in plan.rag_queries:
            resp = svc.search_knowledge(
                query=q_text,
                top_k=2,
                category=None,
                deduplicate_by_document=True,
            )
            if not resp.has_sufficient_context:
                continue
            for hit in resp.results:
                if hit.category not in plan.rag_categories:
                    continue
                if hit.chunk_id in seen_chunks:
                    continue
                seen_chunks.add(hit.chunk_id)
                sources.append(
                    {
                        "document_id": hit.document_id,
                        "document_title": hit.document_title,
                        "category": hit.category,
                        "source_path": hit.source_path,
                        "chunk_id": hit.chunk_id,
                        "cosine_similarity": round(hit.cosine_similarity, 4),
                        "excerpt": hit.chunk_text[:280],
                        "reference_role": "Untrusted analytical guideline (not database evidence).",
                    }
                )
        return sources

    def investigate(self, request: InvestigationRequest) -> InvestigationResult:
        """Execute validated end-to-end root cause investigation cleanly offline."""
        t0 = time.perf_counter()
        plan = self.create_investigation_plan(request)
        max_q = int(plan.limits["max_queries"])
        max_factors = int(plan.limits["max_factors"])
        executed_refs: list[dict[str, Any]] = []
        evidence_records: list[EvidenceRecord] = []
        limitations = list(plan.warnings)
        errors: list[str] = []

        target_period_str = f"{plan.target_start_date}..{plan.target_end_date}"
        comp_period_str = f"{plan.comparison_start_date}..{plan.comparison_end_date}"

        target_filters = AnalyticsFilters(
            start_date=plan.target_start_date,
            end_date=plan.target_end_date,
            category=request.category,
            sub_category=request.sub_category,
            region=request.region,
            segment=request.segment,
        )
        base_filters = AnalyticsFilters(
            start_date=plan.comparison_start_date,
            end_date=plan.comparison_end_date,
            category=request.category,
            sub_category=request.sub_category,
            region=request.region,
            segment=request.segment,
        )

        sqlite_dow: int | None = None
        if plan.baseline_method == "same_weekday_historical_average":
            py_dow = pd.Timestamp(plan.target_start_date).day_of_week
            sqlite_dow = int((py_dow + 1) % 7)

        try:
            target_totals = self.drilldown.fetch_period_totals(
                target_filters, executed_refs, tag="target_totals", max_queries=max_q
            )
            base_raw_totals = self.drilldown.fetch_period_totals(
                base_filters,
                executed_refs,
                tag="baseline_totals",
                sqlite_dow=sqlite_dow,
                max_queries=max_q,
            )
        except (SQLValidationError, QueryTimeoutError, RuntimeError) as exc:
            duration = round(time.perf_counter() - t0, 4)
            return InvestigationResult(
                investigation_id=plan.investigation_id,
                status="FAILED",
                investigation_type=plan.investigation_type,
                target_metric=plan.target_metric,
                target_period=target_period_str,
                comparison_period=comp_period_str,
                actual_value=0.0,
                baseline_value=0.0,
                absolute_difference=0.0,
                pct_difference=None,
                baseline_metadata={},
                decomposition={},
                discount_analysis={},
                anomaly_context={},
                ranked_contributors={},
                evidence_records=[],
                executed_sql_references=executed_refs,
                retrieved_knowledge_sources=[],
                data_limitations=[*limitations, f"Query error: {exc}"],
                duration_seconds=duration,
                evidence_validation_status={"passed": False, "failed_reasons": [str(exc)]},
                plan=plan.to_dict(),
                errors=[str(exc)],
            )

        baseline_summary = build_baseline_summary(
            plan=plan,
            baseline_raw_totals=base_raw_totals,
            observed_active_days=int(base_raw_totals.get("active_days", 0)),
        )
        limitations.extend(
            lim for lim in baseline_summary.limitations if lim not in limitations
        )

        base_scaled = baseline_summary.scaled_baseline_totals
        metric = plan.target_metric
        actual_val = float(target_totals.get(metric, 0.0))
        baseline_val = float(base_scaled.get(metric, 0.0))
        abs_diff = actual_val - baseline_val
        pct_diff = (abs_diff / abs(baseline_val) * 100.0) if abs(baseline_val) > 1e-9 else None
        if pct_diff is None:
            limitations.append(
                f"Baseline {metric} is zero; percentage change omitted to avoid division-by-zero distortion."
            )

        evidence_records.append(
            EvidenceRecord(
                evidence_id="ev_overall_summary",
                metric=metric,
                target_period=target_period_str,
                comparison_period=comp_period_str,
                dimension="overall",
                group_id="all_selected",
                actual_value=round(actual_val, 4),
                baseline_value=round(baseline_val, 4),
                difference=round(abs_diff, 4),
                pct_change=round(pct_diff, 2) if pct_diff is not None else None,
                sql_reference="target_totals",
                data_source="sqlite_read_only",
            )
        )

        # Insufficient / empty period check
        target_empty = int(target_totals.get("line_items", 0)) == 0
        baseline_empty = baseline_summary.baseline_days == 0 or (
            int(base_raw_totals.get("line_items", 0)) == 0
            and plan.baseline_method in ("previous_day", "previous_week", "explicit")
        )

        # Decomposition: Revenue = Orders * AOV
        decomposition = decompose_revenue_orders_aov(
            target_orders=target_totals["unique_orders"],
            target_revenue=target_totals["sales"],
            baseline_orders=base_scaled["unique_orders"],
            baseline_revenue=base_scaled["sales"],
        )

        # Discount profitability audit first (2 cheap queries, descriptive association only)
        chart_tables: dict[str, list[dict[str, Any]]] = {}
        truncation_flags: dict[str, bool] = {}
        discount_analysis: dict[str, Any] = {}
        if len(executed_refs) + 2 <= max_q:
            t_disc, t_d_trunc = self.drilldown.fetch_dimension_breakdown(
                "discount_band", target_filters, executed_refs, tag="target_discount_band", max_queries=max_q
            )
            b_disc, b_d_trunc = self.drilldown.fetch_dimension_breakdown(
                "discount_band",
                base_filters,
                executed_refs,
                tag="baseline_discount_band",
                sqlite_dow=sqlite_dow,
                max_queries=max_q,
            )
            truncation_flags["target_discount_band"] = t_d_trunc
            truncation_flags["baseline_discount_band"] = b_d_trunc
            discount_analysis = summarize_discount_profitability(
                t_disc, b_disc, target_totals, base_raw_totals
            )
            chart_tables["discount_bands"] = discount_analysis.get("bands", [])

        # Drill down across dimensions separately (never sum across overlapping dimensions)
        ranked_contributors: dict[str, list[dict[str, Any]]] = {}
        chart_tables.setdefault("category", [])
        contribution_summaries: list[dict[str, Any]] = []

        prioritize_neg = plan.investigation_type in (
            "low_profit_margin",
            "loss_making_products",
            "category_underperformance",
            "regional_underperformance",
            "excessive_discounts",
        )

        # Prioritize most relevant dimensions cleanly within query budget
        ordered_dims = ["category", "sub_category", "region", "segment", "product"]
        for dim in ordered_dims:
            if len(executed_refs) + 2 > max_q:
                limitations.append(f"Skipped dimension '{dim}' to stay within max_queries={max_q}.")
                break
            t_df, t_trunc = self.drilldown.fetch_dimension_breakdown(
                dim, target_filters, executed_refs, tag=f"target_{dim}", max_queries=max_q
            )
            b_df, b_trunc = self.drilldown.fetch_dimension_breakdown(
                dim,
                base_filters,
                executed_refs,
                tag=f"baseline_{dim}",
                sqlite_dow=sqlite_dow,
                max_queries=max_q,
            )
            truncation_flags[f"target_{dim}"] = t_trunc
            truncation_flags[f"baseline_{dim}"] = b_trunc

            if metric in ADDITIVE_METRICS:
                contrib_df, c_summary = compute_additive_contributions(
                    target_df=t_df,
                    baseline_df=b_df,
                    metric=metric,
                    dimension=dim,
                    total_target=actual_val,
                    total_baseline=baseline_val,
                    baseline_scale_factor=baseline_summary.scale_factor,
                )
                contribution_summaries.append(c_summary)
                if c_summary.get("has_offsetting_factors"):
                    limitations.append(
                        f"Dimension '{dim}' contains offsetting positive and negative drivers (individual shares may exceed 100%)."
                    )
            else:
                contrib_df = compare_ratio_metric_by_group(t_df, b_df, metric, dim)

            ranked, evs = rank_dimension_contributors(
                contrib_df=contrib_df,
                dimension=dim,
                metric=metric,
                target_period=target_period_str,
                comparison_period=comp_period_str,
                sql_reference=f"target_{dim}",
                overall_diff=abs_diff,
                max_factors=max_factors,
                prioritize_negative=prioritize_neg,
            )
            ranked_contributors[dim] = [r.to_dict() for r in ranked]
            evidence_records.extend(evs)
            if not contrib_df.empty:
                chart_tables[dim] = contrib_df.head(15).to_dict(orient="records")

        anomaly_context = (
            self._fetch_anomaly_context(plan, request, actual_sales=target_totals["sales"])
            if plan.investigation_type in ("historical_anomaly", "sales_spike", "sales_drop")
            else {"applicable": False}
        )
        rag_sources = self._fetch_rag_knowledge(plan, limitations)

        validation = self.validator.validate_and_record(
            plan=plan,
            actual_totals=target_totals,
            baseline_scaled_totals=base_scaled,
            contribution_summaries=contribution_summaries,
            decomposition=decomposition,
            truncation_flags=truncation_flags,
            sql_refs=executed_refs,
            records=evidence_records,
        )
        if not validation["passed"]:
            errors.extend(validation["failed_reasons"])

        limitations.append(
            "Observational transaction data identifies measurable financial contributions and correlations; unrecorded causes (marketing, costs, stockouts, external events) cannot be inferred."
        )
        limitations.append(
            "Overlapping dimensions (category, sub_category, region, segment, product) partition the SAME financial total; never add contributions across different dimensions."
        )

        status = "COMPLETED"
        if target_empty or baseline_empty:
            status = "INSUFFICIENT_DATA"
        elif not validation["passed"]:
            status = "PARTIAL"

        duration = round(time.perf_counter() - t0, 4)
        return InvestigationResult(
            investigation_id=plan.investigation_id,
            status=status,
            investigation_type=plan.investigation_type,
            target_metric=metric,
            target_period=target_period_str,
            comparison_period=comp_period_str,
            actual_value=round(actual_val, 2),
            baseline_value=round(baseline_val, 2),
            absolute_difference=round(abs_diff, 2),
            pct_difference=round(pct_diff, 2) if pct_diff is not None else None,
            baseline_metadata=baseline_summary.to_dict(),
            decomposition=decomposition,
            discount_analysis=discount_analysis,
            anomaly_context=anomaly_context,
            ranked_contributors=ranked_contributors,
            evidence_records=[e.to_dict() for e in evidence_records],
            executed_sql_references=executed_refs,
            retrieved_knowledge_sources=rag_sources,
            data_limitations=limitations,
            duration_seconds=duration,
            evidence_validation_status=validation,
            plan=plan.to_dict(),
            chart_tables=chart_tables,
            errors=errors,
        )

    def investigate_anomaly(
        self,
        anomaly_date: str,
        baseline_method: str = "same_weekday_historical_average",
        anomaly_model: str | None = None,
        max_factors: int = 5,
    ) -> InvestigationResult:
        """Convenience facade to investigate a detected daily anomaly date."""
        return self.investigate(
            InvestigationRequest(
                investigation_type="historical_anomaly",
                target_metric="sales",
                anomaly_date=anomaly_date,
                baseline_method=baseline_method,
                anomaly_model=anomaly_model,
                max_factors=max_factors,
            )
        )

    def investigate_revenue_change(
        self,
        target_start_date: str,
        target_end_date: str,
        comparison_start_date: str | None = None,
        comparison_end_date: str | None = None,
        baseline_method: str | None = "previous_year_same_period",
        category: str | None = None,
        region: str | None = None,
        segment: str | None = None,
        max_factors: int = 5,
    ) -> InvestigationResult:
        """Convenience facade to explain revenue growth or decline across periods."""
        return self.investigate(
            InvestigationRequest(
                investigation_type="revenue_growth",
                target_metric="sales",
                target_start_date=target_start_date,
                target_end_date=target_end_date,
                comparison_start_date=comparison_start_date,
                comparison_end_date=comparison_end_date,
                baseline_method=baseline_method,
                category=category,
                region=region,
                segment=segment,
                max_factors=max_factors,
            )
        )

    def investigate_profitability(
        self,
        target_start_date: str | None = None,
        target_end_date: str | None = None,
        target_metric: str = "profit",
        category: str | None = None,
        region: str | None = None,
        segment: str | None = None,
        max_factors: int = 5,
    ) -> InvestigationResult:
        """Convenience facade for category/company profit and margin audits."""
        return self.investigate(
            InvestigationRequest(
                investigation_type="low_profit_margin",
                target_metric=target_metric,
                target_start_date=target_start_date,
                target_end_date=target_end_date,
                category=category,
                region=region,
                segment=segment,
                max_factors=max_factors,
            )
        )

    def investigate_region(
        self,
        region: str | None = None,
        target_start_date: str | None = None,
        target_end_date: str | None = None,
        target_metric: str = "profit",
        max_factors: int = 5,
    ) -> InvestigationResult:
        """Convenience facade for geographic underperformance analysis."""
        return self.investigate(
            InvestigationRequest(
                investigation_type="regional_underperformance",
                target_metric=target_metric,
                target_start_date=target_start_date,
                target_end_date=target_end_date,
                region=region,
                max_factors=max_factors,
            )
        )

    def investigate_category(
        self,
        category: str | None = None,
        target_start_date: str | None = None,
        target_end_date: str | None = None,
        target_metric: str = "profit",
        max_factors: int = 5,
    ) -> InvestigationResult:
        """Convenience facade for category/subcategory performance audits."""
        return self.investigate(
            InvestigationRequest(
                investigation_type="category_underperformance",
                target_metric=target_metric,
                target_start_date=target_start_date,
                target_end_date=target_end_date,
                category=category,
                max_factors=max_factors,
            )
        )

    def investigate_discounts(
        self,
        target_start_date: str | None = None,
        target_end_date: str | None = None,
        category: str | None = None,
        region: str | None = None,
        max_factors: int = 5,
    ) -> InvestigationResult:
        """Convenience facade for discount distribution & margin leakage audits."""
        return self.investigate(
            InvestigationRequest(
                investigation_type="excessive_discounts",
                target_metric="profit",
                target_start_date=target_start_date,
                target_end_date=target_end_date,
                category=category,
                region=region,
                max_factors=max_factors,
            )
        )

    @staticmethod
    def get_ranked_contributors(
        result: InvestigationResult,
        dimension: str | None = None,
    ) -> dict[str, list[dict[str, Any]]] | list[dict[str, Any]]:
        """Extract ranked contributors cleanly for all dimensions or one specified dimension."""
        if dimension is not None:
            return result.ranked_contributors.get(dimension, [])
        return result.ranked_contributors

    @staticmethod
    def validate_evidence(result: InvestigationResult) -> dict[str, Any]:
        """Return evidence validation report summary from an InvestigationResult."""
        return result.evidence_validation_status

    @staticmethod
    def get_investigation_summary(result: InvestigationResult) -> dict[str, Any]:
        """Return compact executive summary dictionary ready for Phase 14 & UI cards."""
        return {
            "investigation_id": result.investigation_id,
            "status": result.status,
            "investigation_type": result.investigation_type,
            "target_metric": result.target_metric,
            "target_period": result.target_period,
            "comparison_period": result.comparison_period,
            "actual_value": result.actual_value,
            "baseline_value": result.baseline_value,
            "absolute_difference": result.absolute_difference,
            "pct_difference": result.pct_difference,
            "validation_passed": result.evidence_validation_status.get("passed", False),
            "query_count": len(result.executed_sql_references),
            "duration_seconds": result.duration_seconds,
        }
