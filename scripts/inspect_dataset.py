"""Inspect and validate the raw Sample Superstore CSV dataset (Phase 3).

This script reads the raw CSV in read-only fashion without modifying any records,
prints summary statistics, and validates row counts and financial totals against
the verified reference values in AGENTS.md.
"""

from pathlib import Path
import sys

import pandas as pd

# Allow running directly via `python scripts/inspect_dataset.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import settings  # noqa: E402

REQUIRED_COLUMNS = [
    "Row ID",
    "Order ID",
    "Order Date",
    "Ship Date",
    "Ship Mode",
    "Customer ID",
    "Customer Name",
    "Segment",
    "Country",
    "City",
    "State",
    "Postal Code",
    "Region",
    "Product ID",
    "Category",
    "Sub-Category",
    "Product Name",
    "Sales",
    "Quantity",
    "Discount",
    "Profit",
]

EXPECTED_METRICS = {
    "order_item_rows": 9994,
    "unique_orders": 5009,
    "unique_customers": 793,
    "unique_products": 1862,
    "total_sales": 2297200.86,
    "total_profit": 286397.02,
    "category_sales": {
        "Technology": 836154.03,
        "Furniture": 741999.80,
        "Office Supplies": 719047.03,
    },
}


def find_superstore_csv(raw_dir: Path | None = None) -> Path:
    """Locate the Sample Superstore CSV inside data/raw/."""
    target_dir = raw_dir or settings.raw_data_dir
    preferred = target_dir / "Sample - Superstore.csv"
    if preferred.is_file():
        return preferred

    csv_files = sorted(target_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"No CSV file found in {target_dir}. Place Sample - Superstore.csv in data/raw/."
        )
    if len(csv_files) > 1:
        names = ", ".join(path.name for path in csv_files)
        raise FileExistsError(
            f"Multiple CSV files found in {target_dir}: {names}. Keep only the Superstore CSV."
        )
    return csv_files[0]


def load_superstore_dataframe(csv_path: Path) -> tuple[pd.DataFrame, str]:
    """Load the CSV using UTF-8 or Windows-1252/Latin-1 fallback without altering values."""
    encodings = ("utf-8-sig", "cp1252", "latin-1")
    last_error: UnicodeDecodeError | None = None
    for encoding in encodings:
        try:
            df = pd.read_csv(csv_path, encoding=encoding, dtype={"Postal Code": str})
            return df, encoding
        except UnicodeDecodeError as exc:
            last_error = exc
    raise UnicodeDecodeError(
        last_error.encoding if last_error else "utf-8",
        last_error.object if last_error else b"",
        last_error.start if last_error else 0,
        last_error.end if last_error else 0,
        f"Failed to decode {csv_path} with {encodings}",
    )


def validate_dataset(df: pd.DataFrame) -> list[str]:
    """Validate required columns, missing values, and AGENTS.md expected totals."""
    errors: list[str] = []

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        errors.append(f"Missing required columns: {missing_cols}")
        return errors

    null_counts = df.isna().sum()
    cols_with_nulls = null_counts[null_counts > 0].to_dict()
    if cols_with_nulls:
        errors.append(f"Unexpected missing values: {cols_with_nulls}")

    actual_rows = len(df)
    if actual_rows != EXPECTED_METRICS["order_item_rows"]:
        errors.append(
            f"Row count mismatch: expected {EXPECTED_METRICS['order_item_rows']}, got {actual_rows}"
        )

    actual_orders = int(df["Order ID"].nunique())
    if actual_orders != EXPECTED_METRICS["unique_orders"]:
        errors.append(
            f"Unique orders mismatch: expected {EXPECTED_METRICS['unique_orders']}, got {actual_orders}"
        )

    actual_customers = int(df["Customer ID"].nunique())
    if actual_customers != EXPECTED_METRICS["unique_customers"]:
        errors.append(
            f"Unique customers mismatch: expected {EXPECTED_METRICS['unique_customers']}, got {actual_customers}"
        )

    actual_products = int(df["Product ID"].nunique())
    if actual_products != EXPECTED_METRICS["unique_products"]:
        errors.append(
            f"Unique products mismatch: expected {EXPECTED_METRICS['unique_products']}, got {actual_products}"
        )

    actual_sales = round(float(df["Sales"].sum()), 2)
    if abs(actual_sales - EXPECTED_METRICS["total_sales"]) > 0.01:
        errors.append(
            f"Total sales mismatch: expected {EXPECTED_METRICS['total_sales']:.2f}, got {actual_sales:.2f}"
        )

    actual_profit = round(float(df["Profit"].sum()), 2)
    if abs(actual_profit - EXPECTED_METRICS["total_profit"]) > 0.01:
        errors.append(
            f"Total profit mismatch: expected {EXPECTED_METRICS['total_profit']:.2f}, got {actual_profit:.2f}"
        )

    category_sales = df.groupby("Category")["Sales"].sum().round(2).to_dict()
    for category, expected_val in EXPECTED_METRICS["category_sales"].items():
        actual_val = float(category_sales.get(category, 0.0))
        if abs(actual_val - expected_val) > 0.01:
            errors.append(
                f"Category '{category}' sales mismatch: expected {expected_val:.2f}, got {actual_val:.2f}"
            )

    return errors


def inspect_dataset(csv_path: Path | None = None) -> int:
    """Run full inspection and print measured statistics to stdout."""
    target_path = csv_path or find_superstore_csv()
    df, encoding = load_superstore_dataframe(target_path)

    print("=== DATASET OVERVIEW ===")
    print(f"File path      : {target_path}")
    print(f"Encoding       : {encoding}")
    print(f"Shape          : {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Columns        : {list(df.columns)}")

    print("\n=== COLUMN DATA TYPES & MISSING VALUES ===")
    for col in df.columns:
        print(f"  {col:<15} dtype={str(df[col].dtype):<10} missing={int(df[col].isna().sum())}")

    exact_dups = int(df.duplicated().sum())
    no_rowid_cols = [c for c in df.columns if c != "Row ID"]
    dups_without_rowid = int(df.duplicated(subset=no_rowid_cols).sum())
    dup_order_product = int(df.duplicated(subset=["Order ID", "Product ID"]).sum())
    print("\n=== DUPLICATE CHECKS ===")
    print(f"Exact duplicate rows                : {exact_dups}")
    print(f"Duplicate rows (excluding Row ID)   : {dups_without_rowid}")
    print(f"Duplicate (Order ID, Product ID)    : {dup_order_product}")

    order_dates = pd.to_datetime(df["Order Date"], format="%m/%d/%Y", errors="coerce")
    ship_dates = pd.to_datetime(df["Ship Date"], format="%m/%d/%Y", errors="coerce")
    invalid_ship_before_order = int((ship_dates < order_dates).sum())
    print("\n=== DATE VALIDATION (%m/%d/%Y) ===")
    print(f"Unparseable Order Date count : {int(order_dates.isna().sum())}")
    print(f"Unparseable Ship Date count  : {int(ship_dates.isna().sum())}")
    print(f"Order Date range             : {order_dates.min().date()} to {order_dates.max().date()}")
    print(f"Ship Date range              : {ship_dates.min().date()} to {ship_dates.max().date()}")
    print(f"Ship Date < Order Date rows  : {invalid_ship_before_order}")

    print("\n=== ENTITY CARDINALITY & SCHEMA NOTES ===")
    print(f"Unique Order IDs    : {df['Order ID'].nunique()}")
    print(f"Unique Customer IDs : {df['Customer ID'].nunique()}")
    print(f"Unique Product IDs  : {df['Product ID'].nunique()}")
    print(f"Unique Product Names: {df['Product Name'].nunique()}")
    prod_id_multi_names = (df.groupby("Product ID")["Product Name"].nunique() > 1).sum()
    prod_name_multi_ids = (df.groupby("Product Name")["Product ID"].nunique() > 1).sum()
    print(f"Product IDs with >1 Product Name : {int(prod_id_multi_names)}")
    print(f"Product Names with >1 Product ID : {int(prod_name_multi_ids)}")

    print("\n=== FINANCIAL & QUANTITY STATISTICS ===")
    print(f"Total Sales    : ${df['Sales'].sum():,.2f}")
    print(f"Total Profit   : ${df['Profit'].sum():,.2f}")
    print(f"Profit Margin  : {(df['Profit'].sum() / df['Sales'].sum()) * 100:.2f}%")
    print(f"Total Quantity : {int(df['Quantity'].sum()):,}")
    for metric in ("Sales", "Quantity", "Discount", "Profit"):
        s = df[metric]
        print(
            f"  {metric:<8} -> min={s.min():.4f}, median={s.median():.4f}, "
            f"mean={s.mean():.4f}, max={s.max():.4f}"
        )

    for group_col in ("Category", "Sub-Category", "Region", "Segment"):
        print(f"\n=== DISTRIBUTION BY {group_col.upper()} ===")
        summary = (
            df.groupby(group_col)
            .agg(rows=("Row ID", "count"), sales=("Sales", "sum"), profit=("Profit", "sum"))
            .sort_values("sales", ascending=False)
        )
        for idx, row in summary.iterrows():
            print(
                f"  {str(idx):<18} rows={int(row['rows']):>4}  "
                f"sales=${row['sales']:>11,.2f}  profit=${row['profit']:>10,.2f}"
            )

    errors = validate_dataset(df)
    print("\n=== VALIDATION AGAINST AGENTS.MD ===")
    if errors:
        print("VALIDATION FAILED:")
        for err in errors:
            print(f"  - {err}")
        return 1

    print("ALL VALIDATION CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(inspect_dataset())
