"""Pytest suite for Phase 3 dataset structure, quality, and financial totals."""

import pandas as pd
import pytest

from scripts.inspect_dataset import (
    EXPECTED_METRICS,
    REQUIRED_COLUMNS,
    find_superstore_csv,
    inspect_dataset,
    load_superstore_dataframe,
    validate_dataset,
)


@pytest.fixture(scope="module")
def superstore_df() -> pd.DataFrame:
    """Load the raw Sample Superstore CSV once for read-only validation tests."""
    csv_path = find_superstore_csv()
    df, _ = load_superstore_dataframe(csv_path)
    return df


def test_superstore_csv_exists_and_has_required_columns(
    superstore_df: pd.DataFrame,
) -> None:
    """Verify the CSV exists in data/raw/ and contains all 21 expected columns."""
    assert list(superstore_df.columns) == REQUIRED_COLUMNS
    assert superstore_df.shape == (9994, 21)


def test_superstore_has_no_missing_values(superstore_df: pd.DataFrame) -> None:
    """Verify zero missing values across every column."""
    assert int(superstore_df.isna().sum().sum()) == 0


def test_superstore_dates_are_valid_and_ordered(superstore_df: pd.DataFrame) -> None:
    """Verify Order Date and Ship Date parse as %m/%d/%Y with Ship Date >= Order Date."""
    order_dates = pd.to_datetime(superstore_df["Order Date"], format="%m/%d/%Y", errors="coerce")
    ship_dates = pd.to_datetime(superstore_df["Ship Date"], format="%m/%d/%Y", errors="coerce")

    assert int(order_dates.isna().sum()) == 0
    assert int(ship_dates.isna().sum()) == 0
    assert int((ship_dates < order_dates).sum()) == 0


def test_superstore_entity_counts_match_agents_md(superstore_df: pd.DataFrame) -> None:
    """Verify unique counts for orders, customers, and products."""
    assert len(superstore_df) == EXPECTED_METRICS["order_item_rows"]
    assert int(superstore_df["Order ID"].nunique()) == EXPECTED_METRICS["unique_orders"]
    assert int(superstore_df["Customer ID"].nunique()) == EXPECTED_METRICS["unique_customers"]
    assert int(superstore_df["Product ID"].nunique()) == EXPECTED_METRICS["unique_products"]


def test_superstore_financial_totals_match_agents_md(
    superstore_df: pd.DataFrame,
) -> None:
    """Verify total sales, total profit, and category sales match AGENTS.md."""
    assert round(float(superstore_df["Sales"].sum()), 2) == EXPECTED_METRICS["total_sales"]
    assert round(float(superstore_df["Profit"].sum()), 2) == EXPECTED_METRICS["total_profit"]

    category_sales = superstore_df.groupby("Category")["Sales"].sum().round(2).to_dict()
    for category, expected_amount in EXPECTED_METRICS["category_sales"].items():
        assert category_sales[category] == expected_amount


def test_validate_dataset_passes_on_real_data_and_flags_discrepancy(
    superstore_df: pd.DataFrame,
) -> None:
    """Verify validate_dataset passes cleanly and catches mismatches on a copy."""
    assert validate_dataset(superstore_df) == []

    tampered = superstore_df.copy()
    tampered.loc[0, "Sales"] = tampered.loc[0, "Sales"] + 100.0
    errors = validate_dataset(tampered)
    assert any("Total sales mismatch" in err for err in errors)


def test_inspect_dataset_cli_returns_zero() -> None:
    """Verify the inspection script runs end-to-end and returns exit code 0."""
    assert inspect_dataset() == 0
