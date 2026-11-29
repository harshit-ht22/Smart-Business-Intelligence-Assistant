"""Consistent formatting and HTML-safe escaping helpers for SmartBI UI."""

import html
from typing import Any


def fmt_currency(value: float | int | None, decimals: int = 2) -> str:
    """Format numeric value as USD currency cleanly."""
    if value is None:
        return "N/A"
    v = float(value)
    if v < 0:
        return f"-${abs(v):,.{decimals}f}"
    return f"${v:,.{decimals}f}"


def fmt_pct(value: float | int | None, decimals: int = 2, signed: bool = False) -> str:
    """Format numeric value as percentage string."""
    if value is None:
        return "N/A"
    v = float(value)
    return f"{v:+.{decimals}f}%" if signed else f"{v:.{decimals}f}%"


def fmt_int(value: float | int | None) -> str:
    """Format integer quantity/count with thousands separators."""
    if value is None:
        return "N/A"
    return f"{int(round(float(value))):,}"


def safe_text(value: Any) -> str:
    """Escape untrusted text cleanly before optional display inside trusted HTML blocks."""
    return html.escape("" if value is None else str(value))
