"""High-level AnalyticsService orchestrating all deterministic BI analytics (Phase 8)."""

from typing import Any

from database.db_service import DatabaseService
from services.analytics.customers import (
    get_customer_retention_summary,
    get_segment_performance,
    get_top_customers_by_profit,
    get_top_customers_by_revenue,
)
from services.analytics.filters import AnalyticsFilters, get_filter_options
from services.analytics.kpis import fetch_kpi_summary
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


class AnalyticsService:
    """Deterministic, Gemini-independent analytics facade backed by read-only SQLite."""

    def __init__(self, db_service: DatabaseService | None = None) -> None:
        """Initialize the service with an existing or default read-only DatabaseService."""
        self.db_service = db_service or DatabaseService()

    def get_overview_kpis(
        self,
        filters: AnalyticsFilters | None = None,
    ) -> KPISummary:
        """Return verified top-level KPIs and period-over-period growth metrics."""
        return fetch_kpi_summary(self.db_service, filters=filters)

    def get_sales_trends(
        self,
        filters: AnalyticsFilters | None = None,
    ) -> dict[str, Any]:
        """Return monthly, quarterly, and yearly sales trends plus extreme periods."""
        monthly = get_monthly_trends(self.db_service, filters=filters)
        quarterly = get_quarterly_trends(self.db_service, filters=filters)
        yearly = get_yearly_trends(self.db_service, filters=filters)

        # Compute extremes directly from the already-fetched monthly DataFrame to avoid extra SQL.
        df = monthly.data
        if df.empty:
            extremes: dict[str, Any] = {
                "empty": True,
                "period_column": "year_month",
                "highest_revenue": None,
                "lowest_revenue": None,
                "highest_profit": None,
                "lowest_profit": None,
            }
        else:
            max_rev = df.sort_values(["revenue", "year_month"], ascending=[False, True]).iloc[0]
            min_rev = df.sort_values(["revenue", "year_month"], ascending=[True, True]).iloc[0]
            max_prof = df.sort_values(["profit", "year_month"], ascending=[False, True]).iloc[0]
            min_prof = df.sort_values(["profit", "year_month"], ascending=[True, True]).iloc[0]
            extremes = {
                "empty": False,
                "period_column": "year_month",
                "highest_revenue": {
                    "period": str(max_rev["year_month"]),
                    "revenue": float(max_rev["revenue"]),
                    "profit": float(max_rev["profit"]),
                },
                "lowest_revenue": {
                    "period": str(min_rev["year_month"]),
                    "revenue": float(min_rev["revenue"]),
                    "profit": float(min_rev["profit"]),
                },
                "highest_profit": {
                    "period": str(max_prof["year_month"]),
                    "revenue": float(max_prof["revenue"]),
                    "profit": float(max_prof["profit"]),
                },
                "lowest_profit": {
                    "period": str(min_prof["year_month"]),
                    "revenue": float(min_prof["revenue"]),
                    "profit": float(min_prof["profit"]),
                },
            }

        return {
            "monthly": monthly,
            "quarterly": quarterly,
            "yearly": yearly,
            "extremes": extremes,
        }

    def get_category_performance(
        self,
        filters: AnalyticsFilters | None = None,
    ) -> dict[str, AnalyticsResult]:
        """Return category and sub-category performance plus loss-making breakdown."""
        categories = get_category_performance(self.db_service, filters=filters)
        sub_categories = get_sub_category_performance(self.db_service, filters=filters)
        loss_makers = get_loss_making_categories_and_subcategories(
            self.db_service, filters=filters
        )
        return {
            "categories": categories,
            "sub_categories": sub_categories,
            "loss_making_categories": loss_makers["categories"],
            "loss_making_sub_categories": loss_makers["sub_categories"],
        }

    def get_product_performance(
        self,
        limit: int = 10,
        filters: AnalyticsFilters | None = None,
    ) -> dict[str, AnalyticsResult]:
        """Return top/bottom product rankings, loss-makers, quantity leaders, and margins."""
        return {
            "top_by_revenue": get_top_products_by_revenue(
                self.db_service, limit=limit, filters=filters
            ),
            "top_by_profit": get_top_products_by_profit(
                self.db_service, limit=limit, filters=filters
            ),
            "bottom_by_profit": get_bottom_products_by_profit(
                self.db_service, limit=limit, filters=filters
            ),
            "loss_making": get_loss_making_products(
                self.db_service, limit=max(limit, 100), filters=filters
            ),
            "top_by_quantity": get_product_quantity_rankings(
                self.db_service, limit=limit, filters=filters
            ),
            "top_by_margin": get_product_profit_margins(
                self.db_service, limit=limit, min_revenue=100.0, filters=filters
            ),
        }

    def get_customer_performance(
        self,
        limit: int = 10,
        filters: AnalyticsFilters | None = None,
    ) -> dict[str, Any]:
        """Return top customers, segment performance, and repeat customer summary."""
        return {
            "top_by_revenue": get_top_customers_by_revenue(
                self.db_service, limit=limit, filters=filters
            ),
            "top_by_profit": get_top_customers_by_profit(
                self.db_service, limit=limit, filters=filters
            ),
            "segments": get_segment_performance(self.db_service, filters=filters),
            "retention": get_customer_retention_summary(
                self.db_service, filters=filters
            ),
        }

    def get_regional_performance(
        self,
        limit: int = 10,
        filters: AnalyticsFilters | None = None,
    ) -> dict[str, AnalyticsResult]:
        """Return regional, state, top/bottom state, and city-level performance."""
        top_bottom_states = get_top_and_bottom_regions_or_states(
            self.db_service,
            level="state",
            limit=min(limit, 5),
            metric="profit",
            filters=filters,
        )
        return {
            "regions": get_region_performance(self.db_service, filters=filters),
            "states": get_state_performance(self.db_service, filters=filters),
            "top_states_by_profit": top_bottom_states["top"],
            "bottom_states_by_profit": top_bottom_states["bottom"],
            "cities": get_city_performance(self.db_service, limit=limit, filters=filters),
        }

    def get_profitability_analysis(
        self,
        filters: AnalyticsFilters | None = None,
    ) -> dict[str, AnalyticsResult]:
        """Return discount tier breakdown and loss-making category/sub-category views."""
        loss_makers = get_loss_making_categories_and_subcategories(
            self.db_service, filters=filters
        )
        return {
            "discount_tiers": get_discount_profitability_analysis(
                self.db_service, filters=filters
            ),
            "loss_making_categories": loss_makers["categories"],
            "loss_making_sub_categories": loss_makers["sub_categories"],
        }

    def get_filter_options(self) -> dict[str, Any]:
        """Return distinct filter dropdown options and dataset date boundaries."""
        return get_filter_options(self.db_service)
