"""FastAPI cloud backend wrapping existing SmartBI Python services."""

import math
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd

from backend.registry import load_evaluation_artifacts, services
from backend.schemas import (
    CopilotAskRequest,
    GeminiProbeRequest,
    InvestigationPayload,
    SQLQueryRequest,
)
from backend.security import (
    DailyGeminiQuotaGuard,
    SlidingWindowRateLimiter,
    parse_allowed_origins,
    sanitize_error_message,
    scrub_pii_from_records,
    scrub_pii_recursive,
)
from database.db_service import DatabaseServiceError, SQLValidationError
from services.analytics.filters import AnalyticsFilters
from services.investigator.models import InvestigationRequest

TABLE_CATALOG: dict[str, dict[str, Any]] = {
    "orders": {
        "description": "Order header records linking orders to customers and locations.",
        "columns": ["order_id", "order_date", "ship_date", "ship_mode", "customer_id", "location_id"],
    },
    "order_items": {
        "description": "Line-item transaction facts: sales, quantity, discount, and profit.",
        "columns": ["row_id", "order_id", "product_id", "sales", "quantity", "discount", "profit"],
    },
    "products": {
        "description": "Normalized product catalog across Technology, Furniture, and Office Supplies.",
        "columns": ["product_id", "category", "sub_category", "product_name"],
    },
    "customers": {
        "description": "Customer segments (individual customer identifiers and names redacted in public mode).",
        "columns": ["segment"],
    },
    "locations": {
        "description": "Geographic hierarchy (country, region, state, city; postal codes redacted).",
        "columns": ["location_id", "country", "region", "state", "city"],
    },
}

app = FastAPI(
    title="SmartBI Cloud API",
    version="1.0.0",
    description="Read-only SQL, Analytics, LSTM Forecasting, 1D-CNN Anomaly Detection, RAG, Root Cause Investigator, and Gemini Copilot API.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=parse_allowed_origins(),
    allow_origin_regex=r"^https://[a-zA-Z0-9-]+\.vercel\.app$",
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)

_general_limiter = SlidingWindowRateLimiter(max_requests=90, window_seconds=60)
_heavy_limiter = SlidingWindowRateLimiter(max_requests=15, window_seconds=60)
_gemini_quota = DailyGeminiQuotaGuard()


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _enforce_rate_limit(request: Request, limiter: SlidingWindowRateLimiter) -> None:
    allowed, retry_after = limiter.allow(_client_ip(request))
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded. Please retry after {retry_after} seconds.",
            headers={"Retry-After": str(retry_after)},
        )


def _df_to_clean_records(df: pd.DataFrame | None) -> list[dict[str, Any]]:
    """Convert DataFrame to JSON-safe dicts with NaN/Inf sanitized and PII removed."""
    if df is None or df.empty:
        return []
    safe_records: list[dict[str, Any]] = []
    for raw_row in df.to_dict(orient="records"):
        clean_row: dict[str, Any] = {}
        for k, v in raw_row.items():
            if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                clean_row[k] = None
            elif hasattr(v, "item"):
                clean_row[k] = v.item()
            else:
                clean_row[k] = v
        safe_records.append(clean_row)
    scrubbed, _ = scrub_pii_from_records(safe_records)
    return scrubbed


def _build_filters(
    start_date: str | None = None,
    end_date: str | None = None,
    category: str | None = None,
    sub_category: str | None = None,
    region: str | None = None,
    state: str | None = None,
    segment: str | None = None,
) -> AnalyticsFilters:
    return AnalyticsFilters(
        start_date=start_date or None,
        end_date=end_date or None,
        category=category if category and category != "All" else None,
        sub_category=sub_category if sub_category and sub_category != "All" else None,
        region=region if region and region != "All" else None,
        state=state if state and state != "All" else None,
        segment=segment if segment and segment != "All" else None,
    )


@app.get("/")
def root_status() -> dict[str, str]:
    """Lightweight root probe for Hugging Face Spaces health checks."""
    return {"service": "SmartBI Cloud API", "status": "ok", "health": "/health"}


@app.get("/health")
def health_check() -> dict[str, Any]:
    """Lightweight health probe for cloud startup and frontend cold-start polling."""
    try:
        health = services.get_startup_health()
        health["gemini_quota"] = _gemini_quota.status()
        return health
    except Exception as exc:
        raise HTTPException(status_code=503, detail=sanitize_error_message(exc)) from exc


@app.get("/api/v1/filters")
def get_filter_options(request: Request) -> dict[str, Any]:
    """Return available dimension values and date bounds from SQLite."""
    _enforce_rate_limit(request, _general_limiter)
    return services.analytics.get_filter_options()


@app.get("/api/v1/overview")
def get_overview_bundle(
    request: Request,
    start_date: str | None = Query(default=None),
    end_date: str | None = Query(default=None),
    category: str | None = Query(default=None),
    region: str | None = Query(default=None),
    segment: str | None = Query(default=None),
) -> dict[str, Any]:
    """Executive Overview KPIs, monthly trends, categories, regions, and anomaly summary."""
    _enforce_rate_limit(request, _general_limiter)
    try:
        flt = _build_filters(
            start_date=start_date,
            end_date=end_date,
            category=category,
            region=region,
            segment=segment,
        )
        kpis = services.analytics.get_overview_kpis(filters=flt)
        trends = services.analytics.get_sales_trends(filters=flt)
        cats = services.analytics.get_category_performance(filters=flt)
        regs = services.analytics.get_regional_performance(limit=10, filters=flt)
        prods = services.analytics.get_product_performance(limit=8, filters=flt)
        anom_summary = services.anomaly.get_anomaly_summary()
        fc_metrics = services.forecasting.get_evaluation_metrics()
        return {
            "kpis": kpis.to_dict(),
            "monthly_trends": _df_to_clean_records(trends["monthly"].data),
            "extremes": trends.get("extremes", {}),
            "categories": _df_to_clean_records(cats["categories"].data),
            "regions": _df_to_clean_records(regs["regions"].data),
            "top_products": _df_to_clean_records(prods["top_by_revenue"].data),
            "loss_making_products": _df_to_clean_records(prods["loss_making"].data),
            "anomaly_summary": anom_summary,
            "forecast_recommended_model": services.forecasting.get_recommended_model()[0],
            "forecast_metrics": fc_metrics,
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=sanitize_error_message(exc)) from exc


@app.get("/api/v1/analytics")
def get_business_analytics(
    request: Request,
    start_date: str | None = Query(default=None),
    end_date: str | None = Query(default=None),
    category: str | None = Query(default=None),
    sub_category: str | None = Query(default=None),
    region: str | None = Query(default=None),
    state: str | None = Query(default=None),
    segment: str | None = Query(default=None),
    top_n: int = Query(default=10, ge=3, le=25),
) -> dict[str, Any]:
    """Deep-dive Business Analytics across trends, categories, products, regions, segments, and discounts."""
    _enforce_rate_limit(request, _general_limiter)
    try:
        flt = _build_filters(
            start_date=start_date,
            end_date=end_date,
            category=category,
            sub_category=sub_category,
            region=region,
            state=state,
            segment=segment,
        )
        kpis = services.analytics.get_overview_kpis(filters=flt)
        trends = services.analytics.get_sales_trends(filters=flt)
        cats = services.analytics.get_category_performance(filters=flt)
        prods = services.analytics.get_product_performance(limit=top_n, filters=flt)
        custs = services.analytics.get_customer_performance(limit=top_n, filters=flt)
        regs = services.analytics.get_regional_performance(limit=top_n, filters=flt)
        prof = services.analytics.get_profitability_analysis(filters=flt)

        return {
            "kpis": kpis.to_dict(),
            "trends": {
                "monthly": _df_to_clean_records(trends["monthly"].data),
                "quarterly": _df_to_clean_records(trends["quarterly"].data),
                "yearly": _df_to_clean_records(trends["yearly"].data),
                "extremes": trends.get("extremes", {}),
            },
            "categories": {
                "categories": _df_to_clean_records(cats["categories"].data),
                "sub_categories": _df_to_clean_records(cats["sub_categories"].data),
                "loss_making_sub_categories": _df_to_clean_records(cats["loss_making_sub_categories"].data),
            },
            "products": {
                "top_by_revenue": _df_to_clean_records(prods["top_by_revenue"].data),
                "top_by_profit": _df_to_clean_records(prods["top_by_profit"].data),
                "loss_making": _df_to_clean_records(prods["loss_making"].data),
            },
            "regions": {
                "regions": _df_to_clean_records(regs["regions"].data),
                "top_states_by_profit": _df_to_clean_records(regs["top_states_by_profit"].data),
                "bottom_states_by_profit": _df_to_clean_records(regs["bottom_states_by_profit"].data),
            },
            "customers": {
                "segments": _df_to_clean_records(custs["segments"].data),
                "retention": custs.get("retention", {}),
            },
            "profitability": {
                "discount_tiers": _df_to_clean_records(prof["discount_tiers"].data),
            },
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=sanitize_error_message(exc)) from exc


@app.get("/api/v1/forecasting")
def get_forecasting_bundle(
    request: Request,
    model_name: str | None = Query(default=None),
    horizon: int = Query(default=6, ge=1, le=12),
) -> dict[str, Any]:
    """Historical monthly series, model comparison metrics, and multi-step future projections."""
    _enforce_rate_limit(request, _general_limiter)
    try:
        available = services.forecasting.get_available_models()
        rec_model, rec_reason = services.forecasting.get_recommended_model()
        chosen = model_name if model_name in available else rec_model
        hist_df = services.forecasting.get_historical_sales()
        fc_series = services.forecasting.forecast_horizon(horizon=horizon, model_name=chosen)
        return {
            "selected_model": chosen,
            "recommended_model": rec_model,
            "recommendation_reason": rec_reason,
            "available_models": available,
            "horizon": horizon,
            "metadata": services.forecasting.get_model_metadata(),
            "evaluation_metrics": services.forecasting.get_evaluation_metrics(),
            "historical_series": _df_to_clean_records(hist_df),
            "forecast_series": fc_series.to_records(),
            "note": "Forecast values are model projections (LSTM vs statistical baselines), not guaranteed future database facts.",
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=sanitize_error_message(exc)) from exc


@app.get("/api/v1/anomalies")
def get_anomaly_bundle(
    request: Request,
    model_name: str | None = Query(default=None),
    start_date: str | None = Query(default=None),
    end_date: str | None = Query(default=None),
    threshold_override: float | None = Query(default=None, gt=0.0),
) -> dict[str, Any]:
    """1D-CNN autoencoder and statistical baseline daily anomaly scoring."""
    _enforce_rate_limit(request, _general_limiter)
    try:
        available = services.anomaly.get_available_models()
        rec_model, rec_reason = services.anomaly.get_recommended_model()
        chosen = model_name if model_name in available else rec_model
        scored_df = services.anomaly.detect_anomalies(
            model_name=chosen,
            start_date=start_date or None,
            end_date=end_date or None,
            threshold_override=threshold_override,
        )
        flagged_df = scored_df[scored_df["is_anomaly"]].sort_values("anomaly_score", ascending=False)
        return {
            "selected_model": chosen,
            "recommended_model": rec_model,
            "recommendation_reason": rec_reason,
            "available_models": available,
            "thresholds": services.anomaly.get_thresholds(),
            "evaluation_metrics": services.anomaly.get_model_metrics(),
            "n_scored_days": int(len(scored_df)),
            "n_potential_anomalies": int(len(flagged_df)),
            "scored_series": _df_to_clean_records(scored_df),
            "flagged_anomalies": _df_to_clean_records(flagged_df.head(40)),
            "synthetic_note": (
                "Superstore has no native anomaly labels; precision/recall metrics were measured on synthetic injected anomalies "
                "and historical flags represent statistical/neural candidates requiring SQL verification."
            ),
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=sanitize_error_message(exc)) from exc


@app.post("/api/v1/investigator")
def run_root_cause_investigation(request: Request, payload: InvestigationPayload) -> dict[str, Any]:
    """Run validated SQL drill-down root cause investigation."""
    _enforce_rate_limit(request, _heavy_limiter)
    try:
        req = InvestigationRequest(
            investigation_type=payload.investigation_type,
            metric=payload.metric,
            start_date=payload.start_date,
            end_date=payload.end_date,
            comparison_start_date=payload.comparison_start_date,
            comparison_end_date=payload.comparison_end_date,
            category=payload.category if payload.category != "All" else None,
            sub_category=payload.sub_category if payload.sub_category != "All" else None,
            region=payload.region if payload.region != "All" else None,
            segment=payload.segment if payload.segment != "All" else None,
            baseline_method=payload.baseline_method,
            anomaly_model=payload.anomaly_model,
            include_rag=payload.include_rag,
            top_n=payload.top_n,
        )
        result = services.investigator.investigate(req)
        return scrub_pii_recursive(result.to_dict())
    except Exception as exc:
        raise HTTPException(status_code=400, detail=sanitize_error_message(exc)) from exc


@app.get("/api/v1/knowledge/stats")
def get_knowledge_stats(request: Request) -> dict[str, Any]:
    """Return ChromaDB index health, categories, and document inventory."""
    _enforce_rate_limit(request, _general_limiter)
    return {
        "health": services.rag.check_index_health(),
        "stats": services.rag.get_knowledge_base_stats(),
        "categories": services.rag.get_available_categories(),
    }


@app.get("/api/v1/knowledge/search")
def search_knowledge_base(
    request: Request,
    q: str = Query(..., min_length=2, max_length=300),
    top_k: int = Query(default=5, ge=1, le=12),
    category: str | None = Query(default=None),
) -> dict[str, Any]:
    """Semantic search over the curated 36-document ChromaDB knowledge base."""
    _enforce_rate_limit(request, _general_limiter)
    cat = None if not category or category == "All" else category
    resp = services.rag.search_knowledge(query=q, top_k=top_k, category=cat)
    return resp.to_dict()


@app.post("/api/v1/copilot")
def ask_business_copilot(request: Request, payload: CopilotAskRequest) -> dict[str, Any]:
    """Run unified BusinessAssistantService with rate-limiting, daily Gemini cap, and PII scrubbing."""
    _enforce_rate_limit(request, _heavy_limiter)
    use_gemini = payload.use_gemini
    quota_note: str | None = None
    if use_gemini:
        allowed, used, cap = _gemini_quota.consume_if_available()
        if not allowed:
            use_gemini = False
            quota_note = (
                f"Daily live Gemini quota cap ({used}/{cap}) reached for this public demo; "
                "returned verified deterministic fallback response from SQLite + models."
            )
    try:
        resp = services.assistant.ask(
            question=payload.question,
            session_id=payload.session_id,
            start_date=payload.start_date,
            end_date=payload.end_date,
            category=payload.category if payload.category != "All" else None,
            sub_category=payload.sub_category if payload.sub_category != "All" else None,
            region=payload.region if payload.region != "All" else None,
            segment=payload.segment if payload.segment != "All" else None,
            forecast_horizon=payload.forecast_horizon,
            forecast_model=payload.forecast_model,
            anomaly_model=payload.anomaly_model,
            anomaly_date=payload.anomaly_date,
            use_gemini=use_gemini,
        )
        data = scrub_pii_recursive(resp.to_dict())
        if quota_note:
            data.setdefault("limitations", []).insert(0, quota_note)
        data["gemini_quota"] = _gemini_quota.status()
        return data
    except Exception as exc:
        raise HTTPException(status_code=400, detail=sanitize_error_message(exc)) from exc


@app.get("/api/v1/evaluation")
def get_evaluation_artifacts(request: Request) -> dict[str, Any]:
    """Return frozen Phase 7-16 evaluation JSON artifacts."""
    _enforce_rate_limit(request, _general_limiter)
    return load_evaluation_artifacts()


@app.get("/api/v1/data/tables")
def list_or_preview_tables(
    request: Request,
    table: str | None = Query(default=None),
    page: int = Query(default=1, ge=1, le=500),
    page_size: int = Query(default=25, ge=5, le=100),
) -> dict[str, Any]:
    """Return relational table metadata and paginated read-only preview with strict PII redaction."""
    _enforce_rate_limit(request, _general_limiter)
    counts: dict[str, int] = {}
    for tbl in TABLE_CATALOG:
        res = services.db.execute_query(f"SELECT COUNT(*) AS cnt FROM {tbl}")
        counts[tbl] = int(res.rows[0][0]) if res.rows else 0

    selected = table if table in TABLE_CATALOG else "orders"
    total_rows = counts[selected]
    offset = (page - 1) * page_size
    cols = ", ".join(TABLE_CATALOG[selected]["columns"])
    safe_sql = (
        f"SELECT {cols} FROM {selected} "
        f"WHERE rowid > ? ORDER BY rowid ASC LIMIT {int(page_size)}"
    )
    q_res = services.db.execute_query(safe_sql, params=[int(offset)])
    rows_dict = [dict(zip(q_res.columns, r)) for r in q_res.rows]
    rows, redacted = scrub_pii_from_records(rows_dict)
    return {
        "catalog": TABLE_CATALOG,
        "table_counts": counts,
        "selected_table": selected,
        "page": page,
        "page_size": page_size,
        "total_rows": total_rows,
        "pii_redacted": redacted or selected in {"customers", "locations"},
        "rows": rows,
    }


@app.post("/api/v1/data/query")
def execute_readonly_sql(request: Request, payload: SQLQueryRequest) -> dict[str, Any]:
    """Validate and run custom read-only SELECT / WITH...SELECT query via SQLSafetyValidator."""
    _enforce_rate_limit(request, _heavy_limiter)
    try:
        res = services.db.execute_query(payload.sql)
        rows_dict = [dict(zip(res.columns, r)) for r in res.rows]
        rows, redacted = scrub_pii_from_records(rows_dict)
        return {
            "columns": [c for c in res.columns if c.lower() not in {"customer_name", "customer_id", "postal_code"}],
            "row_count": len(rows),
            "applied_limit": res.applied_limit,
            "execution_time_ms": round(float(res.execution_time_ms), 2),
            "pii_redacted": redacted,
            "rows": rows,
        }
    except SQLValidationError as exc:
        raise HTTPException(status_code=403, detail=f"Blocked by SQLSafetyValidator: {sanitize_error_message(exc)}") from exc
    except DatabaseServiceError as exc:
        raise HTTPException(status_code=400, detail=sanitize_error_message(exc)) from exc


@app.get("/api/v1/system/health")
def get_system_health_details(request: Request) -> dict[str, Any]:
    """Detailed system diagnostics without exposing secrets."""
    _enforce_rate_limit(request, _general_limiter)
    health = services.get_startup_health()
    caps = services.assistant.get_supported_capabilities()
    arts = load_evaluation_artifacts()
    return {
        "health": health,
        "capabilities": caps,
        "gemini_quota": _gemini_quota.status(),
        "artifact_presence": {k: v is not None for k, v in arts.items()},
    }


@app.post("/api/v1/system/probe-gemini")
def probe_gemini_connection(request: Request, payload: GeminiProbeRequest) -> dict[str, Any]:
    """Explicit user-triggered Gemini ping (protected by rate-limit and daily cap)."""
    _enforce_rate_limit(request, _heavy_limiter)
    if not payload.confirm:
        return {"status": "CANCELLED"}
    allowed, used, cap = _gemini_quota.consume_if_available()
    if not allowed:
        return {
            "status": "QUOTA_CAPPED",
            "error": f"Daily Gemini demo quota ({used}/{cap}) reached.",
        }
    result = services.run_live_gemini_probe()
    result["gemini_quota"] = _gemini_quota.status()
    return result


@app.get("/api/v1/about")
def get_about_metadata(request: Request) -> dict[str, Any]:
    """Structured database, architecture, normalization, and academic submission summary."""
    _enforce_rate_limit(request, _general_limiter)
    return {
        "project_name": "SmartBI — Smart Business Intelligence Assistant",
        "academic_focus": "Database for Data Science + Deep Learning + Grounded RAG/LLM Integration",
        "dataset": {
            "name": "Sample Superstore Sales (Synthetic Academic Benchmark)",
            "date_range": "2014-01-03 to 2017-12-30",
            "order_items": 9994,
            "orders": 5009,
            "customers": 793,
            "products": 1862,
            "locations": 632,
            "total_sales": 2297200.86,
            "total_profit": 286397.02,
            "profit_margin_pct": 12.47,
        },
        "normalization": [
            {"form": "1NF", "detail": "Atomic line-item attributes per row_id, single-valued dates, metrics, and identifiers."},
            {"form": "2NF", "detail": "Order attributes (order_date, ship_date, customer_id, location_id) moved from line-items to orders table."},
            {"form": "3NF & Practical Balance", "detail": "Customers, products, and locations separated into entity tables to remove transitive dependencies while keeping analytics JOIN depth to 1-2 hops."},
        ],
        "security_layers": [
            "SQLGlot AST parser allowing only single SELECT or WITH...SELECT statements",
            "Blocked DML/DDL/Admin statements (DROP, DELETE, UPDATE, INSERT, ALTER, PRAGMA, ATTACH, VACUUM)",
            "SQLite read-only URI (?mode=ro) + PRAGMA query_only = ON + automatic row limit cap",
            "Strict PII redaction removing customer_name, customer_id, and postal_code in public API mode",
            "Server-side GEMINI_API_KEY isolation, per-IP rate limiting, and daily Gemini quota protection",
        ],
        "ai_pipeline": [
            "Natural Language Question -> Intent Classification & Scope Validation",
            "Gemini Text-to-SQL -> SQLSafetyValidator -> Read-Only SQLite Execution",
            "Forecasting (LSTM + Seasonal Naive/ETS) & Anomaly Detection (1D-CNN + Z-Score/STL)",
            "ChromaDB + all-MiniLM-L6-v2 RAG (36 docs / 62 chunks) + Root Cause Investigator SQL Drill-Down",
            "Evidence-Verified Business Explanation separating DB facts, model estimates, and retrieved knowledge",
        ],
    }
