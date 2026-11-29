"""Load the validated Sample Superstore CSV into the normalized SQLite database."""

import argparse
from collections import Counter
import logging
from pathlib import Path
import sqlite3
import sys

import pandas as pd

# Allow running directly via `python scripts/load_database.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import settings  # noqa: E402
from scripts.inspect_dataset import (  # noqa: E402
    find_superstore_csv,
    load_superstore_dataframe,
    validate_dataset,
)

EXPECTED_TABLES = ("customers", "locations", "products", "orders", "order_items")
DEFAULT_SCHEMA_PATH = PROJECT_ROOT / "database" / "schema.sql"

logger = logging.getLogger(__name__)


def _select_canonical_product_name(group: pd.DataFrame) -> str:
    """Choose a deterministic canonical product name for a Product ID.

    Rule: pick the most frequent Product Name for the Product ID; break ties
    by lexicographically smallest name.
    """
    counts = Counter(group["Product Name"].astype(str))
    # Sort by (-frequency, product_name) for deterministic tie-breaking
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0]


def _check_functional_dependencies(df: pd.DataFrame) -> None:
    """Verify key functional dependencies before normalizing into 5 tables."""
    if df["Row ID"].nunique() != len(df):
        raise ValueError("Row ID is not unique across all CSV rows; cannot use as PK.")

    for col in ("Customer Name", "Segment"):
        if int((df.groupby("Customer ID")[col].nunique() > 1).sum()) > 0:
            raise ValueError(f"Customer ID has conflicting values for {col}.")

    order_attrs = (
        "Order Date",
        "Ship Date",
        "Ship Mode",
        "Customer ID",
        "Country",
        "City",
        "State",
        "Postal Code",
        "Region",
    )
    for col in order_attrs:
        if int((df.groupby("Order ID")[col].nunique() > 1).sum()) > 0:
            raise ValueError(f"Order ID has conflicting values for {col}.")

    for col in ("Category", "Sub-Category"):
        if int((df.groupby("Product ID")[col].nunique() > 1).sum()) > 0:
            raise ValueError(f"Product ID has conflicting values for {col}.")


def prepare_normalized_records(df: pd.DataFrame) -> dict[str, list[tuple]]:
    """Transform the raw Superstore DataFrame into normalized table tuples."""
    _check_functional_dependencies(df)

    work = df.copy()
    order_dt = pd.to_datetime(work["Order Date"], format="%m/%d/%Y", errors="raise")
    ship_dt = pd.to_datetime(work["Ship Date"], format="%m/%d/%Y", errors="raise")
    if int((ship_dt < order_dt).sum()) > 0:
        raise ValueError("Found rows where Ship Date is earlier than Order Date.")

    work["order_date_iso"] = order_dt.dt.strftime("%Y-%m-%d")
    work["ship_date_iso"] = ship_dt.dt.strftime("%Y-%m-%d")
    work["Postal Code"] = work["Postal Code"].astype(str)

    customers_df = (
        work[["Customer ID", "Customer Name", "Segment"]]
        .drop_duplicates(subset=["Customer ID"])
        .sort_values("Customer ID")
    )
    customers = [
        (str(r["Customer ID"]), str(r["Customer Name"]), str(r["Segment"]))
        for _, r in customers_df.iterrows()
    ]

    locations_df = (
        work[["Country", "City", "State", "Postal Code", "Region"]]
        .drop_duplicates()
        .sort_values(["Country", "Region", "State", "City", "Postal Code"])
    )
    locations = [
        (
            str(r["Country"]),
            str(r["City"]),
            str(r["State"]),
            str(r["Postal Code"]),
            str(r["Region"]),
        )
        for _, r in locations_df.iterrows()
    ]

    products = []
    for product_id, group in work.groupby("Product ID", sort=True):
        first_row = group.iloc[0]
        canonical_name = _select_canonical_product_name(group)
        products.append(
            (
                str(product_id),
                str(first_row["Category"]),
                str(first_row["Sub-Category"]),
                canonical_name,
            )
        )

    orders_df = (
        work[
            [
                "Order ID",
                "order_date_iso",
                "ship_date_iso",
                "Ship Mode",
                "Customer ID",
                "Country",
                "City",
                "State",
                "Postal Code",
                "Region",
            ]
        ]
        .drop_duplicates(subset=["Order ID"])
        .sort_values("Order ID")
    )
    orders_raw = [
        (
            str(r["Order ID"]),
            str(r["order_date_iso"]),
            str(r["ship_date_iso"]),
            str(r["Ship Mode"]),
            str(r["Customer ID"]),
            (
                str(r["Country"]),
                str(r["City"]),
                str(r["State"]),
                str(r["Postal Code"]),
                str(r["Region"]),
            ),
        )
        for _, r in orders_df.iterrows()
    ]

    order_items_df = work.sort_values("Row ID")
    order_items = [
        (
            int(r["Row ID"]),
            str(r["Order ID"]),
            str(r["Product ID"]),
            str(r["Product Name"]),
            float(r["Sales"]),
            int(r["Quantity"]),
            float(r["Discount"]),
            float(r["Profit"]),
        )
        for _, r in order_items_df.iterrows()
    ]

    return {
        "customers": customers,
        "locations": locations,
        "products": products,
        "orders_raw": orders_raw,
        "order_items": order_items,
    }


def _existing_tables(conn: sqlite3.Connection) -> set[str]:
    """Return user-created table names currently present in the SQLite database."""
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
    ).fetchall()
    return {row[0] for row in rows}


def load_database(
    csv_path: Path | None = None,
    db_path: Path | None = None,
    schema_path: Path | None = None,
    overwrite: bool = False,
    records_override: dict[str, list[tuple]] | None = None,
) -> dict[str, int]:
    """Create (if needed) and idempotently load the normalized SQLite database.

    Refuses to silently overwrite an existing non-matching database file unless
    `overwrite=True` is explicitly passed.
    """
    target_csv = csv_path or find_superstore_csv()
    target_db = db_path or settings.database_path
    target_schema = schema_path or DEFAULT_SCHEMA_PATH

    if not target_schema.is_file():
        raise FileNotFoundError(f"Schema file not found: {target_schema}")

    if records_override is None:
        df, encoding = load_superstore_dataframe(target_csv)
        logger.info("Loaded CSV %s (%s encoding, %d rows).", target_csv, encoding, len(df))
        validation_errors = validate_dataset(df)
        if validation_errors:
            raise ValueError(
                "Source CSV failed validation: " + "; ".join(validation_errors)
            )
        records = prepare_normalized_records(df)
    else:
        records = records_override

    db_existed_before = target_db.exists()
    if db_existed_before and overwrite:
        logger.warning("Overwrite requested; removing existing database at %s.", target_db)
        target_db.unlink()
        db_existed_before = False

    target_db.parent.mkdir(parents=True, exist_ok=True)
    schema_sql = target_schema.read_text(encoding="utf-8")

    conn = sqlite3.connect(target_db)
    try:
        conn.execute("PRAGMA foreign_keys = ON;")

        if db_existed_before:
            existing = _existing_tables(conn)
            if existing and set(EXPECTED_TABLES) != existing:
                raise FileExistsError(
                    f"Existing database at {target_db} has unexpected tables {sorted(existing)}. "
                    "Refusing to silently overwrite."
                )
            if not existing:
                raise FileExistsError(
                    f"File already exists at {target_db} without expected schema. "
                    "Refusing to silently overwrite."
                )
            logger.info(
                "Existing database detected at %s; running idempotent insert without overwriting.",
                target_db,
            )

        with conn:
            conn.executescript(schema_sql)
            # executescript commits implicitly; re-ensure FK enforcement and open transaction
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("BEGIN;")

            conn.executemany(
                """
                INSERT OR IGNORE INTO customers (customer_id, customer_name, segment)
                VALUES (?, ?, ?)
                """,
                records["customers"],
            )
            conn.executemany(
                """
                INSERT OR IGNORE INTO locations (country, city, state, postal_code, region)
                VALUES (?, ?, ?, ?, ?)
                """,
                records["locations"],
            )

            location_rows = conn.execute(
                "SELECT location_id, country, city, state, postal_code, region FROM locations"
            ).fetchall()
            location_lookup = {
                (row[1], row[2], row[3], row[4], row[5]): row[0] for row in location_rows
            }

            orders = []
            for order_id, order_date, ship_date, ship_mode, customer_id, loc_key in records[
                "orders_raw"
            ]:
                if loc_key not in location_lookup:
                    raise KeyError(f"Missing location_id for order {order_id}: {loc_key}")
                orders.append(
                    (
                        order_id,
                        order_date,
                        ship_date,
                        ship_mode,
                        customer_id,
                        location_lookup[loc_key],
                    )
                )

            conn.executemany(
                """
                INSERT OR IGNORE INTO products (product_id, category, sub_category, product_name)
                VALUES (?, ?, ?, ?)
                """,
                records["products"],
            )
            conn.executemany(
                """
                INSERT OR IGNORE INTO orders (
                    order_id, order_date, ship_date, ship_mode, customer_id, location_id
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                orders,
            )
            conn.executemany(
                """
                INSERT OR IGNORE INTO order_items (
                    row_id, order_id, product_id, product_name,
                    sales, quantity, discount, profit
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                records["order_items"],
            )

            counts = {
                table: int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
                for table in EXPECTED_TABLES
            }
        return counts
    except Exception:
        if conn.in_transaction:
            conn.rollback()
        conn.close()
        if not db_existed_before and target_db.exists():
            # Avoid leaving behind an incomplete newly created database file
            target_db.unlink()
        raise
    else:
        conn.close()


def main() -> int:
    """CLI entry point for loading the Superstore dataset into SQLite."""
    parser = argparse.ArgumentParser(description="Load Sample Superstore CSV into SQLite.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Explicitly rebuild the database if it already exists.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    counts = load_database(overwrite=args.overwrite)
    print("=== DATABASE LOAD SUMMARY ===")
    for table, count in counts.items():
        print(f"  {table:<12}: {count:,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
