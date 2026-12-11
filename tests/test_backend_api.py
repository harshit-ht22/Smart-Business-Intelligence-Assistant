"""Automated test suite for isolated FastAPI backend endpoints."""

import pytest
from starlette.testclient import TestClient

from backend.main import app

client = TestClient(app)


def test_root_and_vercel_cors_headers():
    """Verify root probe and CORS headers allow *.vercel.app origins safely."""
    root_res = client.get("/")
    assert root_res.status_code == 200
    assert root_res.json()["status"] == "ok"

    cors_res = client.get("/health", headers={"Origin": "https://smartbi-demo.vercel.app"})
    assert cors_res.status_code == 200
    assert cors_res.headers.get("access-control-allow-origin") == "https://smartbi-demo.vercel.app"


def test_health_check_endpoint():
    """Verify /health returns 200 with component statuses and no secrets."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["database_ready"] is True
    assert data["lstm_ready"] is True
    assert data["cnn_ready"] is True
    assert data["rag_ready"] is True
    assert "gemini_quota" in data
    assert "gemini_api_key" not in data


def test_overview_bundle_kpi_parity():
    """Verify /api/v1/overview returns verified dataset totals."""
    response = client.get("/api/v1/overview")
    assert response.status_code == 200
    data = response.json()
    kpis = data["kpis"]
    assert kpis["total_revenue"] == 2297200.86
    assert kpis["total_profit"] == 286397.02
    assert kpis["profit_margin_pct"] == 12.47
    assert kpis["total_orders"] == 5009
    assert len(data["monthly_trends"]) == 48
    assert len(data["categories"]) == 3


def test_analytics_endpoint():
    """Verify /api/v1/analytics returns trends, categories, products, regions, and discounts."""
    response = client.get("/api/v1/analytics")
    assert response.status_code == 200
    data = response.json()
    assert "kpis" in data
    assert "trends" in data
    assert "categories" in data
    assert "products" in data
    assert "regions" in data
    assert "profitability" in data
    # Check that customer PII is not leaked in records
    for cust in data.get("customers", {}).get("segments", []):
        assert "customer_name" not in cust
        assert "customer_id" not in cust


def test_forecasting_endpoint():
    """Verify /api/v1/forecasting returns available models and projection series."""
    response = client.get("/api/v1/forecasting?horizon=3")
    assert response.status_code == 200
    data = response.json()
    assert "selected_model" in data
    assert "forecast_series" in data
    assert len(data["forecast_series"]) == 3


def test_anomalies_endpoint():
    """Verify /api/v1/anomalies returns scored series and metrics."""
    response = client.get("/api/v1/anomalies?model_name=seasonal_residual_zscore")
    assert response.status_code == 200
    data = response.json()
    assert data["selected_model"] == "seasonal_residual_zscore"
    assert data["n_scored_days"] > 0
    assert "synthetic_note" in data


def test_knowledge_stats_and_search():
    """Verify ChromaDB stats and semantic search."""
    stats_res = client.get("/api/v1/knowledge/stats")
    assert stats_res.status_code == 200
    assert stats_res.json()["health"]["healthy"] is True

    search_res = client.get("/api/v1/knowledge/search?q=technology+profitability")
    assert search_res.status_code == 200
    data = search_res.json()
    assert "results" in data
    assert len(data["results"]) > 0


def test_tables_endpoint_pii_redaction():
    """Verify /api/v1/data/tables redacts customer PII."""
    res = client.get("/api/v1/data/tables?table=customers&page=1&page_size=5")
    assert res.status_code == 200
    data = res.json()
    for row in data["rows"]:
        assert "customer_name" not in row
        assert "customer_id" not in row


def test_sql_query_safety_validation():
    """Verify /api/v1/data/query allows safe SELECT and blocks dangerous SQL."""
    safe_res = client.post(
        "/api/v1/data/query",
        json={"sql": "SELECT category, ROUND(SUM(sales), 2) AS total FROM products p JOIN order_items oi ON p.product_id = oi.product_id GROUP BY category"},
    )
    assert safe_res.status_code == 200
    assert safe_res.json()["row_count"] == 3

    # DDL / DML should be rejected with 403
    drop_res = client.post("/api/v1/data/query", json={"sql": "DROP TABLE products"})
    assert drop_res.status_code == 403
    assert "Blocked by SQLSafetyValidator" in drop_res.json()["detail"]


def test_about_endpoint():
    """Verify /api/v1/about returns project architecture and normalization details."""
    res = client.get("/api/v1/about")
    assert res.status_code == 200
    data = res.json()
    assert "dataset" in data
    assert data["dataset"]["total_sales"] == 2297200.86
    assert "normalization" in data
    assert "security_layers" in data
