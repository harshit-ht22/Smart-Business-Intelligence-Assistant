"""Reusable parameterized filtering and filter-option lookup for analytics (Phase 8)."""

from dataclasses import asdict, dataclass, replace
from datetime import date, datetime, timedelta
from typing import Any

from database.db_service import DatabaseService, QueryResult


def _clean_optional_text(value: str | None) -> str | None:
    """Normalize empty/whitespace strings to None."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"Filter value must be a string or None, got {type(value).__name__}.")
    cleaned = value.strip()
    return cleaned if cleaned else None


def _parse_iso_date(value: str, field_name: str) -> date:
    """Validate and parse an ISO YYYY-MM-DD date string."""
    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError as exc:
        raise ValueError(
            f"{field_name} must be a valid ISO date in YYYY-MM-DD format, got {value!r}."
        ) from exc


@dataclass(frozen=True)
class AnalyticsFilters:
    """Optional filter dimensions shared across all business analytics functions."""

    start_date: str | None = None
    end_date: str | None = None
    category: str | None = None
    sub_category: str | None = None
    region: str | None = None
    state: str | None = None
    segment: str | None = None

    def __post_init__(self) -> None:
        """Normalize text filters and validate ISO dates and date ordering."""
        norm_start = _clean_optional_text(self.start_date)
        norm_end = _clean_optional_text(self.end_date)

        parsed_start = _parse_iso_date(norm_start, "start_date") if norm_start else None
        parsed_end = _parse_iso_date(norm_end, "end_date") if norm_end else None

        if parsed_start and parsed_end and parsed_start > parsed_end:
            raise ValueError(
                f"start_date ({norm_start}) cannot be after end_date ({norm_end})."
            )

        object.__setattr__(self, "start_date", norm_start)
        object.__setattr__(self, "end_date", norm_end)
        object.__setattr__(self, "category", _clean_optional_text(self.category))
        object.__setattr__(self, "sub_category", _clean_optional_text(self.sub_category))
        object.__setattr__(self, "region", _clean_optional_text(self.region))
        object.__setattr__(self, "state", _clean_optional_text(self.state))
        object.__setattr__(self, "segment", _clean_optional_text(self.segment))

    def to_dict(self) -> dict[str, str | None]:
        """Return normalized filter values as a plain dictionary."""
        return asdict(self)


# Canonical joined FROM clause shared across analytics queries so all filter columns
# remain consistently reachable without duplicating join logic.
STANDARD_JOIN_FROM = """
FROM order_items oi
JOIN orders o ON oi.order_id = o.order_id
JOIN products p ON oi.product_id = p.product_id
JOIN customers c ON o.customer_id = c.customer_id
JOIN locations l ON o.location_id = l.location_id
""".strip()


def build_where_clause(filters: AnalyticsFilters | None = None) -> tuple[str, list[Any]]:
    """Build a parameterized SQL WHERE clause and parameter list from AnalyticsFilters."""
    active = filters or AnalyticsFilters()
    conditions = ["1 = 1"]
    params: list[Any] = []

    if active.start_date is not None:
        conditions.append("o.order_date >= ?")
        params.append(active.start_date)
    if active.end_date is not None:
        conditions.append("o.order_date <= ?")
        params.append(active.end_date)
    if active.category is not None:
        conditions.append("p.category = ?")
        params.append(active.category)
    if active.sub_category is not None:
        conditions.append("p.sub_category = ?")
        params.append(active.sub_category)
    if active.region is not None:
        conditions.append("l.region = ?")
        params.append(active.region)
    if active.state is not None:
        conditions.append("l.state = ?")
        params.append(active.state)
    if active.segment is not None:
        conditions.append("c.segment = ?")
        params.append(active.segment)

    return "WHERE " + " AND ".join(conditions), params


def build_previous_period_filters(
    filters: AnalyticsFilters | None = None,
) -> tuple[AnalyticsFilters | None, str | None]:
    """Return filters for an equal-length immediately preceding date range, if bounded."""
    active = filters or AnalyticsFilters()
    if active.start_date is None or active.end_date is None:
        return None, None

    start_dt = _parse_iso_date(active.start_date, "start_date")
    end_dt = _parse_iso_date(active.end_date, "end_date")
    span_days = (end_dt - start_dt).days
    prev_end = start_dt - timedelta(days=1)
    prev_start = prev_end - timedelta(days=span_days)

    prev_filters = replace(
        active,
        start_date=prev_start.isoformat(),
        end_date=prev_end.isoformat(),
    )
    note = f"{active.start_date}..{active.end_date} vs {prev_filters.start_date}..{prev_filters.end_date}"
    return prev_filters, note


def execute_filtered_query(
    db: DatabaseService,
    sql: str,
    filters: AnalyticsFilters | None = None,
    extra_params: list[Any] | None = None,
) -> tuple[QueryResult, dict[str, str | None], tuple[str | None, str | None]]:
    """Execute a parameterized analytics query and attach filter metadata."""
    active = filters or AnalyticsFilters()
    _, filter_params = build_where_clause(active)
    params = filter_params + (extra_params or [])
    result = db.execute_query(sql, params=params)
    return result, active.to_dict(), (active.start_date, active.end_date)


def get_filter_options(db: DatabaseService) -> dict[str, Any]:
    """Retrieve available distinct filter values and date bounds from the database."""
    categories = [
        r[0]
        for r in db.execute_query(
            "SELECT DISTINCT category FROM products ORDER BY category ASC"
        ).rows
    ]
    sub_categories = [
        r[0]
        for r in db.execute_query(
            "SELECT DISTINCT sub_category FROM products ORDER BY sub_category ASC"
        ).rows
    ]
    regions = [
        r[0]
        for r in db.execute_query(
            "SELECT DISTINCT region FROM locations ORDER BY region ASC"
        ).rows
    ]
    states = [
        r[0]
        for r in db.execute_query(
            "SELECT DISTINCT state FROM locations ORDER BY state ASC"
        ).rows
    ]
    segments = [
        r[0]
        for r in db.execute_query(
            "SELECT DISTINCT segment FROM customers ORDER BY segment ASC"
        ).rows
    ]
    date_row = db.execute_query(
        "SELECT MIN(order_date), MAX(order_date) FROM orders"
    ).rows[0]

    return {
        "categories": categories,
        "sub_categories": sub_categories,
        "regions": regions,
        "states": states,
        "segments": segments,
        "min_order_date": date_row[0],
        "max_order_date": date_row[1],
    }
