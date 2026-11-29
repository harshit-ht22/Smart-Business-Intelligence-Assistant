"""Consistent, reusable Plotly chart builders for SmartBI."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from app.theme import CHART_SEQUENCE, COLORS


def _base_layout(fig: go.Figure, title: str, height: int = 360) -> go.Figure:
    """Apply uniform SaaS light theme typography, margins, gridlines, and hover mode."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=COLORS["text"]), x=0.0, xanchor="left"),
        height=height,
        paper_bgcolor=COLORS["card"],
        plot_bgcolor=COLORS["card"],
        font=dict(color=COLORS["text"], size=12),
        margin=dict(l=48, r=24, t=52, b=44),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    fig.update_xaxes(showgrid=False, linecolor=COLORS["border"])
    fig.update_yaxes(gridcolor=COLORS["border"], zerolinecolor="#CBD5E1")
    return fig


def _empty_figure(title: str, message: str = "No observations match the selected filters.") -> go.Figure:
    """Return clean empty-state figure instead of crashing or showing fake data."""
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=13, color=COLORS["secondary_text"]),
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return _base_layout(fig, title=title, height=300)


def build_dual_trend_chart(
    df: pd.DataFrame,
    x_col: str,
    title: str = "Monthly Revenue & Profit Trend (USD)",
    rev_col: str = "revenue",
    profit_col: str = "profit",
) -> go.Figure:
    """Build bar (revenue) + line (profit) chart with consistent zero-baseline formatting."""
    if df is None or df.empty or x_col not in df.columns:
        return _empty_figure(title)

    fig = make_subplots(specs=[[{"secondary_y": False}]])
    fig.add_trace(
        go.Bar(
            x=df[x_col],
            y=df[rev_col],
            name="Revenue (USD)",
            marker_color=COLORS["primary"],
            opacity=0.88,
            hovertemplate="%{x}<br>Revenue: $%{y:,.2f}<extra></extra>",
        )
    )
    if profit_col in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df[x_col],
                y=df[profit_col],
                name="Profit (USD)",
                mode="lines+markers",
                line=dict(color=COLORS["positive"], width=2.4),
                marker=dict(size=5),
                hovertemplate="%{x}<br>Profit: $%{y:,.2f}<extra></extra>",
            )
        )
    fig.update_yaxes(title_text="Amount (USD)", tickprefix="$")
    return _base_layout(fig, title=title, height=360)


def build_horizontal_bar_chart(
    df: pd.DataFrame,
    y_col: str,
    x_col: str,
    title: str,
    x_label: str = "USD",
    is_currency: bool = True,
    is_pct: bool = False,
    height: int = 360,
    max_label_chars: int = 36,
) -> go.Figure:
    """Build sorted horizontal bar chart preserving negative values visually."""
    if df is None or df.empty or y_col not in df.columns or x_col not in df.columns:
        return _empty_figure(title)

    work = df.copy()
    work["_label"] = work[y_col].astype(str).apply(
        lambda s: s[: max_label_chars - 3] + "..." if len(s) > max_label_chars else s
    )
    work = work.iloc[::-1].reset_index(drop=True)
    colors = [COLORS["positive"] if float(v) >= 0 else COLORS["negative"] for v in work[x_col]]
    fmt_prefix = "$" if is_currency else ""
    fmt_suffix = "%" if is_pct else ""

    fig = go.Figure(
        go.Bar(
            y=work["_label"],
            x=work[x_col],
            orientation="h",
            marker_color=colors,
            hovertemplate=f"%{{y}}<br>{x_label}: {fmt_prefix}%{{x:,.2f}}{fmt_suffix}<extra></extra>",
        )
    )
    fig.update_xaxes(title_text=x_label, tickprefix=fmt_prefix, ticksuffix=fmt_suffix, zeroline=True)
    fig.update_layout(hovermode="closest")
    return _base_layout(fig, title=title, height=height)


def build_grouped_bar_chart(
    df: pd.DataFrame,
    x_col: str,
    y_cols: list[tuple[str, str]],
    title: str,
    y_title: str = "USD",
    is_currency: bool = True,
) -> go.Figure:
    """Build grouped comparison bar chart (e.g. Regional Revenue vs Profit or MAE across models)."""
    if df is None or df.empty or x_col not in df.columns:
        return _empty_figure(title)

    fig = go.Figure()
    prefix = "$" if is_currency else ""
    for idx, (col, label) in enumerate(y_cols):
        if col not in df.columns:
            continue
        fig.add_trace(
            go.Bar(
                x=df[x_col],
                y=df[col],
                name=label,
                marker_color=CHART_SEQUENCE[idx % len(CHART_SEQUENCE)],
                hovertemplate=f"%{{x}}<br>{label}: {prefix}%{{y:,.2f}}<extra></extra>",
            )
        )
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text=y_title, tickprefix=prefix)
    return _base_layout(fig, title=title, height=350)


def build_donut_chart(
    df: pd.DataFrame,
    names_col: str,
    values_col: str,
    title: str,
) -> go.Figure:
    """Build clean category contribution donut chart (positive shares only)."""
    if df is None or df.empty or names_col not in df.columns or values_col not in df.columns:
        return _empty_figure(title)
    pos = df[df[values_col] > 0].copy()
    if pos.empty:
        return _empty_figure(title, "No positive contribution values to display.")
    fig = px.pie(
        pos,
        names=names_col,
        values=values_col,
        hole=0.52,
        color_discrete_sequence=CHART_SEQUENCE,
    )
    fig.update_traces(
        textposition="inside",
        textinfo="percent+label",
        hovertemplate="%{label}<br>Sales: $%{value:,.2f} (%{percent})<extra></extra>",
    )
    fig.update_layout(hovermode="closest")
    return _base_layout(fig, title=title, height=350)


def build_discount_scatter_chart(
    df: pd.DataFrame,
    x_col: str = "avg_discount",
    y_col: str = "profit",
    size_col: str = "revenue",
    label_col: str = "sub_category",
    title: str = "Average Discount vs Total Profit by Sub-Category (Descriptive Only)",
) -> go.Figure:
    """Scatter plot illustrating discount-profitability association without causal claims."""
    if df is None or df.empty or x_col not in df.columns or y_col not in df.columns:
        return _empty_figure(title)

    work = df.copy()
    work["_margin_sign"] = work[y_col].apply(lambda v: "Net Profitable" if float(v) >= 0 else "Net Loss")
    fig = px.scatter(
        work,
        x=x_col,
        y=y_col,
        size=work[size_col].clip(lower=1.0) if size_col in work.columns else None,
        color="_margin_sign",
        color_discrete_map={"Net Profitable": COLORS["positive"], "Net Loss": COLORS["negative"]},
        hover_name=label_col if label_col in work.columns else None,
        hover_data={x_col: ":.3f", y_col: ":,.2f"},
    )
    fig.add_hline(y=0.0, line_dash="dash", line_color="#94A3B8")
    fig.update_xaxes(title_text="Average Line-Item Discount Ratio")
    fig.update_yaxes(title_text="Profit (USD)", tickprefix="$")
    fig.update_layout(hovermode="closest")
    return _base_layout(fig, title=title, height=380)


def build_forecast_chart(
    hist_df: pd.DataFrame,
    test_pred_df: pd.DataFrame | None,
    future_df: pd.DataFrame | None,
    selected_model: str,
    title: str = "Monthly Sales: Historical Actuals, Backtest & Hypothetical Projection",
) -> go.Figure:
    """Plot historical sales, 2017 rolling backtest comparison, and dashed hypothetical forecast."""
    if hist_df is None or hist_df.empty:
        return _empty_figure(title)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=hist_df["year_month"],
            y=hist_df["sales"],
            name="Historical Actuals (2014–2017)",
            mode="lines+markers",
            line=dict(color=COLORS["primary"], width=2.4),
            marker=dict(size=4),
            hovertemplate="%{x}<br>Actual: $%{y:,.2f}<extra></extra>",
        )
    )

    if test_pred_df is not None and not test_pred_df.empty and "target_month" in test_pred_df.columns:
        sub = test_pred_df
        if "protocol" in sub.columns:
            sub = sub[sub["protocol"] == "rolling_one_step"]
        if "model_name" in sub.columns:
            m_sub = sub[sub["model_name"] == selected_model]
            if not m_sub.empty:
                fig.add_trace(
                    go.Scatter(
                        x=m_sub["target_month"],
                        y=m_sub["predicted_sales"],
                        name=f"2017 Backtest ({selected_model})",
                        mode="lines+markers",
                        line=dict(color=COLORS["info_sky"], width=2.0, dash="dot"),
                        hovertemplate="%{x}<br>2017 Backtest: $%{y:,.2f}<extra></extra>",
                    )
                )

    if future_df is not None and not future_df.empty:
        last_hist_x = str(hist_df["year_month"].iloc[-1])
        last_hist_y = float(hist_df["sales"].iloc[-1])
        xs = [last_hist_x] + [str(v) for v in future_df["forecast_period"]]
        ys = [last_hist_y] + [float(v) for v in future_df["predicted_sales"]]
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                name=f"Hypothetical Projection ({selected_model})",
                mode="lines+markers",
                line=dict(color=COLORS["warning"], width=2.6, dash="dash"),
                marker=dict(size=7, symbol="diamond"),
                hovertemplate="%{x}<br>Hypothetical Est.: $%{y:,.2f}<extra></extra>",
            )
        )

    fig.update_yaxes(title_text="Monthly Sales (USD)", tickprefix="$")
    return _base_layout(fig, title=title, height=400)


def build_anomaly_sales_chart(
    scored_df: pd.DataFrame,
    title: str = "Daily Historical Sales & Flagged Anomaly Candidates",
) -> go.Figure:
    """Plot daily sales line overlaid with detected anomaly candidate markers."""
    if scored_df is None or scored_df.empty:
        return _empty_figure(title)

    y_col = "actual_sales" if "actual_sales" in scored_df.columns else "sales"
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=scored_df["order_date"],
            y=scored_df[y_col],
            name="Actual Daily Sales (USD)",
            mode="lines",
            line=dict(color=COLORS["primary"], width=1.6),
            hovertemplate="%{x}<br>Sales: $%{y:,.2f}<extra></extra>",
        )
    )
    flagged = scored_df[scored_df["is_anomaly"] == True]  # noqa: E712
    if not flagged.empty:
        fig.add_trace(
            go.Scatter(
                x=flagged["order_date"],
                y=flagged[y_col],
                name="Flagged Candidate (Unverified)",
                mode="markers",
                marker=dict(color=COLORS["negative"], size=8, symbol="circle-open", line=dict(width=2)),
                hovertemplate="%{x}<br>Candidate Sales: $%{y:,.2f}<extra></extra>",
            )
        )
    fig.update_yaxes(title_text="Daily Sales (USD)", tickprefix="$")
    return _base_layout(fig, title=title, height=340)


def build_anomaly_score_chart(
    scored_df: pd.DataFrame,
    threshold: float,
    title: str = "Anomaly Detector Score vs Frozen Validation Threshold",
) -> go.Figure:
    """Plot causal anomaly score over time with threshold dashed baseline."""
    if scored_df is None or scored_df.empty:
        return _empty_figure(title)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=scored_df["order_date"],
            y=scored_df["anomaly_score"],
            name="Anomaly Score",
            mode="lines",
            line=dict(color=COLORS["slate"], width=1.5),
            hovertemplate="%{x}<br>Score: %{y:.5f}<extra></extra>",
        )
    )
    fig.add_hline(
        y=float(threshold),
        line_dash="dash",
        line_color=COLORS["negative"],
        annotation_text=f"Threshold ({threshold:.5f})",
        annotation_position="top left",
    )
    fig.update_yaxes(title_text="Anomaly Score")
    return _base_layout(fig, title=title, height=300)


def build_waterfall_chart(
    labels: list[str],
    values: list[float],
    measures: list[str],
    title: str = "Single-Dimension Contribution Bridge (USD)",
) -> go.Figure:
    """Build non-overlapping additive waterfall chart (baseline -> drivers -> target total)."""
    if not labels or not values:
        return _empty_figure(title)

    fig = go.Figure(
        go.Waterfall(
            orientation="v",
            measure=measures,
            x=labels,
            y=values,
            increasing=dict(marker=dict(color=COLORS["positive"])),
            decreasing=dict(marker=dict(color=COLORS["negative"])),
            totals=dict(marker=dict(color=COLORS["primary"])),
            connector=dict(line=dict(color="#CBD5E1")),
            hovertemplate="%{x}<br>USD Impact: $%{y:,.2f}<extra></extra>",
        )
    )
    fig.update_yaxes(title_text="USD", tickprefix="$")
    return _base_layout(fig, title=title, height=360)


def build_confusion_matrix_heatmap(
    tp: int,
    fp: int,
    fn: int,
    tn: int,
    title: str = "Synthetic Test Confusion Matrix",
) -> go.Figure:
    """Plot 2x2 anomaly confusion matrix with exact counts."""
    z = [[tn, fp], [fn, tp]]
    text = [[f"TN: {tn}", f"FP: {fp}"], [f"FN: {fn}", f"TP: {tp}"]]
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=["Pred Normal", "Pred Anomaly"],
            y=["Actual Normal", "Actual Anomaly"],
            text=text,
            texttemplate="%{text}",
            colorscale=[[0.0, "#F1F5F9"], [1.0, "#244BDB"]],
            showscale=False,
        )
    )
    fig.update_layout(hovermode="closest")
    return _base_layout(fig, title=title, height=280)
