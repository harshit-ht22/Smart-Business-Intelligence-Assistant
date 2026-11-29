"""Deterministic, bounded InvestigationPlanner (Phase 13)."""

from datetime import date, datetime, timedelta
import uuid

from services.investigator.models import (
    BASELINE_METHODS,
    INVESTIGATION_TYPES,
    SUPPORTED_METRICS,
    InvestigationPlan,
    InvestigationRequest,
)

DEFAULT_DATASET_START = "2014-01-03"
DEFAULT_DATASET_END = "2017-12-30"


def _parse_date(value: str, field_name: str) -> date:
    """Validate strict ISO YYYY-MM-DD date string."""
    try:
        return datetime.strptime(value.strip(), "%Y-%m-%d").date()
    except (ValueError, AttributeError) as exc:
        raise ValueError(
            f"{field_name} must be a valid ISO YYYY-MM-DD date, got {value!r}."
        ) from exc


def _shift_year_safe(d: date, years: int) -> date:
    """Shift calendar date by integer years, handling Feb 29 leap-year safely."""
    try:
        return d.replace(year=d.year + years)
    except ValueError:
        return d.replace(year=d.year + years, day=28)


def _shift_previous_month_span(start: date, end: date) -> tuple[date, date]:
    """Compute preceding month interval cleanly."""
    prev_end = start - timedelta(days=1)
    prev_start = prev_end.replace(day=1)
    return prev_start, prev_end


class InvestigationPlanner:
    """Creates validated, deterministic investigation plans without requiring Gemini API access."""

    def __init__(
        self,
        dataset_min_date: str = DEFAULT_DATASET_START,
        dataset_max_date: str = DEFAULT_DATASET_END,
    ) -> None:
        self.dataset_min_date = dataset_min_date
        self.dataset_max_date = dataset_max_date

    def create_plan(self, request: InvestigationRequest) -> InvestigationPlan:
        """Validate request inputs and generate a bounded multi-dimension investigation plan."""
        inv_type = request.investigation_type.strip()
        if inv_type not in INVESTIGATION_TYPES:
            raise ValueError(
                f"Unsupported investigation_type {inv_type!r}. "
                f"Supported workflows: {INVESTIGATION_TYPES}."
            )
        if request.target_metric not in SUPPORTED_METRICS:
            raise ValueError(
                f"Unsupported target_metric {request.target_metric!r}. "
                f"Supported metrics: {SUPPORTED_METRICS}."
            )
        if request.max_factors <= 0 or request.max_queries <= 0 or request.max_seconds <= 0:
            raise ValueError("Investigation budget limits (max_factors, max_queries, max_seconds) must be > 0.")

        warnings: list[str] = []

        # Resolve target date boundaries cleanly per investigation workflow
        if inv_type in ("sales_spike", "sales_drop", "historical_anomaly"):
            target_day = request.anomaly_date or request.target_start_date
            if not target_day:
                raise ValueError(
                    f"Investigation type {inv_type!r} requires `anomaly_date` or `target_start_date`."
                )
            start_dt = _parse_date(target_day, "anomaly_date")
            end_dt = _parse_date(request.target_end_date, "target_end_date") if request.target_end_date else start_dt
        else:
            start_dt = _parse_date(request.target_start_date or self.dataset_min_date, "target_start_date")
            end_dt = _parse_date(request.target_end_date or self.dataset_max_date, "target_end_date")

        if start_dt > end_dt:
            raise ValueError(
                f"Target start date ({start_dt.isoformat()}) cannot be after end date ({end_dt.isoformat()})."
            )

        target_start = start_dt.isoformat()
        target_end = end_dt.isoformat()

        # Validate or auto-select comparison baseline strategy & window
        baseline_method = request.baseline_method
        if request.comparison_start_date or request.comparison_end_date:
            if not (request.comparison_start_date and request.comparison_end_date):
                raise ValueError(
                    "Both comparison_start_date and comparison_end_date must be provided for explicit comparison."
                )
            c_start = _parse_date(request.comparison_start_date, "comparison_start_date")
            c_end = _parse_date(request.comparison_end_date, "comparison_end_date")
            if c_start > c_end:
                raise ValueError("comparison_start_date cannot be after comparison_end_date.")
            baseline_method = baseline_method or "explicit"
            comp_start, comp_end = c_start.isoformat(), c_end.isoformat()
        else:
            if baseline_method is None:
                if inv_type in ("sales_spike", "sales_drop", "historical_anomaly") and start_dt == end_dt:
                    baseline_method = "same_weekday_historical_average"
                elif inv_type in ("revenue_growth", "revenue_decline"):
                    baseline_method = "previous_year_same_period"
                else:
                    # For full-dataset structural audits (2014..2017), default comparison to prior-year or full-period benchmark
                    if target_start == self.dataset_min_date and target_end == self.dataset_max_date:
                        baseline_method = "previous_year_same_period"
                        # Automatically compare latest year 2017 vs 2016 unless explicit range passed
                        if inv_type in ("regional_underperformance", "category_underperformance", "low_profit_margin", "excessive_discounts", "loss_making_products"):
                            target_start = "2017-01-01"
                            target_end = self.dataset_max_date
                            start_dt = date(2017, 1, 1)
                            end_dt = _parse_date(self.dataset_max_date, "dataset_max_date")
                            warnings.append(
                                "Structural full-range default focused target comparison on latest full year 2017 vs 2016 baseline; full 2014-2017 structural audit also supported via explicit dates."
                            )
                    else:
                        baseline_method = "previous_year_same_period"

            if baseline_method not in BASELINE_METHODS:
                raise ValueError(
                    f"Unsupported baseline_method {baseline_method!r}. Supported: {BASELINE_METHODS}."
                )

            db_min_dt = _parse_date(self.dataset_min_date, "dataset_min_date")
            if baseline_method == "previous_day":
                d = start_dt - timedelta(days=1)
                span_days = (end_dt - start_dt).days
                comp_start = (d - timedelta(days=span_days)).isoformat()
                comp_end = d.isoformat()
            elif baseline_method == "previous_week":
                comp_start = (start_dt - timedelta(days=7)).isoformat()
                comp_end = (end_dt - timedelta(days=7)).isoformat()
            elif baseline_method == "previous_month":
                ps, pe = _shift_previous_month_span(start_dt, end_dt)
                comp_start, comp_end = ps.isoformat(), pe.isoformat()
                if (end_dt - start_dt).days != (pe - ps).days:
                    warnings.append(
                        f"Unequal period lengths: target ({(end_dt - start_dt).days + 1}d) vs baseline ({(pe - ps).days + 1}d); normalized per-day comparison applies."
                    )
            elif baseline_method == "previous_year_same_period":
                comp_start = _shift_year_safe(start_dt, -1).isoformat()
                comp_end = _shift_year_safe(end_dt, -1).isoformat()
                if comp_start < self.dataset_min_date:
                    # Fallback gracefully to trailing_28d_average when 1 year of prior history does not exist
                    if (start_dt - db_min_dt).days >= 7:
                        baseline_method = "trailing_28d_average"
                        comp_end = (start_dt - timedelta(days=1)).isoformat()
                        comp_start = max(db_min_dt, start_dt - timedelta(days=28)).isoformat()
                        warnings.append(
                            "Requested prior-year period precedes dataset start (2014-01-03); fell back to causal trailing average."
                        )
            elif baseline_method == "trailing_28d_average":
                comp_end = (start_dt - timedelta(days=1)).isoformat()
                comp_start = max(db_min_dt, start_dt - timedelta(days=28)).isoformat()
            elif baseline_method == "same_weekday_historical_average":
                comp_start = self.dataset_min_date
                comp_end = (start_dt - timedelta(days=1)).isoformat()
            else:
                raise ValueError("Explicit baseline requires comparison_start_date and comparison_end_date.")

        if baseline_method in ("same_weekday_historical_average", "trailing_28d_average", "previous_day", "previous_week") and target_start <= self.dataset_min_date:
            raise ValueError(
                f"Insufficient prior history before {target_start} for causal baseline {baseline_method!r}."
            )

        dimensions = ("category", "sub_category", "region", "state", "segment", "product")
        required_evidence = (
            "overall_totals",
            "order_aov_decomposition",
            "category_contributions",
            "sub_category_contributions",
            "region_contributions",
            "segment_contributions",
            "product_contributions",
            "discount_band_profitability",
        )

        rag_query_map = {
            "sales_spike": ("How should unusual daily sales spikes be investigated safely?", "What is revenue concentration and enterprise order impact?"),
            "sales_drop": ("How should sudden revenue drops be investigated step by step?", "How do weekday seasonality and zero sales days affect daily series?"),
            "revenue_growth": ("How are Year-over-Year and Month-over-Month revenue growth interpreted?", "Which product categories and regions drive revenue growth?"),
            "revenue_decline": ("How should sudden revenue drops be investigated step by step?", "How do discounts and segment shifts affect revenue decline?"),
            "low_profit_margin": ("Why can high revenue coexist with low profit?", "How should excessive discounts and margin leakage be audited?"),
            "loss_making_products": ("How should product-level losses and multi-name product IDs be diagnosed?", "Which Superstore sub-categories are losing money overall?"),
            "regional_underperformance": ("How should regional underperformance and city collisions be analyzed?", "Which geographic dimensions drive profit differences across regions?"),
            "excessive_discounts": ("How should excessive discounts be audited without claiming causal proof?", "What is the correlation between discount bands and profit margin?"),
            "category_underperformance": ("How should category and sub-category performance losses be analyzed?", "Which furniture sub-categories generate cumulative net losses?"),
            "historical_anomaly": ("How should unusual sales spikes or potential historical anomalies be investigated?", "How should 1D-CNN reconstruction scores be interpreted vs verified SQL facts?"),
        }

        return InvestigationPlan(
            investigation_id=f"inv_{uuid.uuid4().hex[:10]}",
            investigation_type=inv_type,
            target_metric=request.target_metric,
            target_start_date=target_start,
            target_end_date=target_end,
            baseline_method=baseline_method,
            comparison_start_date=comp_start,
            comparison_end_date=comp_end,
            dimensions=dimensions,
            required_evidence=required_evidence,
            rag_queries=rag_query_map[inv_type],
            rag_categories=("investigation_guidelines", "business_analytics", "business_kpi_definitions", "anomaly_detection"),
            filters_applied={
                "category": request.category,
                "sub_category": request.sub_category,
                "region": request.region,
                "segment": request.segment,
            },
            limits={
                "max_factors": request.max_factors,
                "max_queries": request.max_queries,
                "max_seconds": request.max_seconds,
            },
            warnings=tuple(warnings),
        )
