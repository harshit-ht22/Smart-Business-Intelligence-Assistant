"""Deterministic business analytics engine package (Phase 8)."""

from services.analytics.customers import (
    get_customer_retention_summary,
    get_segment_performance,
    get_top_customers_by_profit,
    get_top_customers_by_revenue,
)
from services.analytics.filters import (
    AnalyticsFilters,
    build_where_clause,
    get_filter_options,
)
from services.analytics.kpis import (
    calculate_average_order_value,
    calculate_growth_rate,
    calculate_profit_margin,
    fetch_kpi_summary,
)
from services.analytics.models import AnalyticsResult, KPISummary
from services.analytics.products import (
    get_bottom_products_by_profit,
    get_loss_making_products,
    get_product_profit_margins,
    get_product_quantity_rankings,
    get_top_products_by_profit,
    get_top_products_by_revenue,
)
from services.analytics.regions import (
    get_city_performance,
    get_region_performance,
    get_state_performance,
    get_top_and_bottom_regions_or_states,
)
from services.analytics.sales import (
    get_category_performance,
    get_discount_profitability_analysis,
    get_extreme_performing_periods,
    get_loss_making_categories_and_subcategories,
    get_monthly_trends,
    get_quarterly_trends,
    get_sub_category_performance,
    get_yearly_trends,
)
from services.analytics.service import AnalyticsService

__all__ = [
    "AnalyticsFilters",
    "AnalyticsResult",
    "AnalyticsService",
    "KPISummary",
    "build_where_clause",
    "calculate_average_order_value",
    "calculate_growth_rate",
    "calculate_profit_margin",
    "fetch_kpi_summary",
    "get_bottom_products_by_profit",
    "get_category_performance",
    "get_city_performance",
    "get_customer_retention_summary",
    "get_discount_profitability_analysis",
    "get_extreme_performing_periods",
    "get_filter_options",
    "get_loss_making_categories_and_subcategories",
    "get_loss_making_products",
    "get_monthly_trends",
    "get_product_profit_margins",
    "get_product_quantity_rankings",
    "get_quarterly_trends",
    "get_region_performance",
    "get_segment_performance",
    "get_state_performance",
    "get_sub_category_performance",
    "get_top_and_bottom_regions_or_states",
    "get_top_customers_by_profit",
    "get_top_customers_by_revenue",
    "get_top_products_by_profit",
    "get_top_products_by_revenue",
    "get_yearly_trends",
]
