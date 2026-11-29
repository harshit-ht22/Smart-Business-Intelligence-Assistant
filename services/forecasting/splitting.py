"""Chronological train-validation-test splitting without shuffling (Phase 9)."""

from dataclasses import dataclass
import pandas as pd

DEFAULT_TRAIN_END = "2015-12"
DEFAULT_VAL_END = "2016-12"


@dataclass(frozen=True)
class ChronologicalSplit:
    """Strictly time-ordered train, validation, and test partitions."""

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    train_range: tuple[str, str]
    validation_range: tuple[str, str]
    test_range: tuple[str, str]


def split_monthly_chronologically(
    monthly_df: pd.DataFrame,
    train_end: str = DEFAULT_TRAIN_END,
    val_end: str = DEFAULT_VAL_END,
    period_col: str = "year_month",
) -> ChronologicalSplit:
    """Split a sorted monthly series into train / validation / test by year_month.

    Default split:
    - Training:   2014-01 .. 2015-12 (24 months)
    - Validation: 2016-01 .. 2016-12 (12 months)
    - Testing:    2017-01 .. 2017-12 (12 months)
    """
    if monthly_df.empty:
        raise ValueError("Cannot split an empty monthly DataFrame.")

    work = monthly_df.sort_values(period_col).reset_index(drop=True)
    if work[period_col].duplicated().any():
        raise ValueError(f"Duplicate {period_col} entries found before splitting.")

    train_df = work[work[period_col] <= train_end].copy().reset_index(drop=True)
    val_df = (
        work[(work[period_col] > train_end) & (work[period_col] <= val_end)]
        .copy()
        .reset_index(drop=True)
    )
    test_df = work[work[period_col] > val_end].copy().reset_index(drop=True)

    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError(
            f"Empty partition produced for train_end={train_end!r}, val_end={val_end!r}: "
            f"sizes=({len(train_df)}, {len(val_df)}, {len(test_df)})."
        )

    assert_no_partition_overlap(train_df, val_df, test_df, period_col=period_col)

    return ChronologicalSplit(
        train=train_df,
        validation=val_df,
        test=test_df,
        train_range=(str(train_df[period_col].iloc[0]), str(train_df[period_col].iloc[-1])),
        validation_range=(str(val_df[period_col].iloc[0]), str(val_df[period_col].iloc[-1])),
        test_range=(str(test_df[period_col].iloc[0]), str(test_df[period_col].iloc[-1])),
    )


def assert_no_partition_overlap(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    period_col: str = "year_month",
) -> None:
    """Verify strict chronological order and zero timestamp overlap across partitions."""
    train_max = str(train_df[period_col].max())
    val_min = str(val_df[period_col].min())
    val_max = str(val_df[period_col].max())
    test_min = str(test_df[period_col].min())

    if not (train_max < val_min and val_max < test_min):
        raise ValueError(
            "Chronological split ordering violated: "
            f"train_max={train_max}, val=({val_min}..{val_max}), test_min={test_min}."
        )

    train_set = set(train_df[period_col])
    val_set = set(val_df[period_col])
    test_set = set(test_df[period_col])
    if (train_set & val_set) or (val_set & test_set) or (train_set & test_set):
        raise ValueError("Overlapping target timestamps detected between partitions.")
