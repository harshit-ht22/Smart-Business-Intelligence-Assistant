"""Sales Forecasting page backed by Phase 9-10 ForecastingService."""

import pandas as pd
import streamlit as st

from app.charts import build_forecast_chart, build_grouped_bar_chart
from app.components.kpi_cards import render_kpi_cards, render_page_header
from app.formatters import fmt_currency, fmt_pct
from app.service_registry import get_forecasting_service


def render_forecasting_page() -> None:
    """Render historical monthly sales, 2017 backtest comparison, and hypothetical projections."""
    render_page_header(
        title="Sales Forecasting",
        subtitle="Chronological monthly forecasts comparing statistical baselines vs Keras LSTM (global Superstore totals; 2014–2017 history).",
        badge_text="Phase 10 Artifacts",
        badge_tone="info",
    )

    fc_svc = get_forecasting_service()
    available_models = fc_svc.get_available_models()
    rec_model, rationale = fc_svc.get_recommended_model()

    if not available_models:
        st.error("No forecasting models or historical series are available.")
        return

    c1, c2, c3 = st.columns([2, 1, 2])
    with c1:
        default_idx = available_models.index(rec_model) if rec_model in available_models else 0
        selected_model = st.selectbox(
            "Select Forecasting Model",
            options=available_models,
            index=default_idx,
            help="Models trained strictly on 2014–2015 train split; validated on 2016; tested on 2017.",
        )
    with c2:
        horizon = st.selectbox("Forecast Horizon (Months)", options=[1, 3, 6], index=1)
    with c3:
        st.info(f"Validation-Recommended Model: **{rec_model}**  \n{rationale or 'Lowest 2016 validation MAE.'}")

    st.caption(
        "Scope Note: Models were trained globally on total monthly Superstore sales (`n=48` months: 2014-01 to 2017-12) "
        "and therefore do not produce category-specific or region-specific forecasts. Forecasts beyond December 2017 "
        "are hypothetical projections from historical patterns, not live operational predictions, without calibrated confidence intervals."
    )

    try:
        hist_df = fc_svc.get_historical_sales()
        fc_series = fc_svc.forecast_horizon(horizon=int(horizon), model_name=selected_model)
        future_df = pd.DataFrame(fc_series.to_records())
    except FileNotFoundError as exc:
        st.error(f"Required model artifact missing: {exc}")
        return
    except Exception as exc:
        st.error(f"Forecast generation failed: {exc}")
        return

    test_df = fc_svc.get_test_predictions_dataframe()
    comp_rolling = fc_svc.get_comparison_dataframe("rolling_one_step")

    # Show Phase 10 metrics for Seasonal Naive vs LSTM and selected model
    sn_row = comp_rolling[comp_rolling["model_name"] == "seasonal_naive"].iloc[0] if (not comp_rolling.empty and "seasonal_naive" in comp_rolling["model_name"].values) else None
    lstm_row = comp_rolling[comp_rolling["model_name"] == "lstm"].iloc[0] if (not comp_rolling.empty and "lstm" in comp_rolling["model_name"].values) else None
    sel_row = comp_rolling[comp_rolling["model_name"] == selected_model].iloc[0] if (not comp_rolling.empty and selected_model in comp_rolling["model_name"].values) else None

    kpi_items = [
        {
            "label": f"Next Month Estimate ({fc_series.forecast_periods[0]})",
            "value": fmt_currency(fc_series.predicted_sales[0]),
            "sub": f"Hypothetical projection ({selected_model})",
        },
        {
            "label": "Seasonal Naive 2017 Test MAE",
            "value": fmt_currency(sn_row["test_mae"]) if sn_row is not None else "N/A",
            "sub": f"sMAPE: {fmt_pct(sn_row['test_smape'])}" if sn_row is not None else "",
            "sub_color": "#15803D",
        },
        {
            "label": "LSTM 2017 Test MAE",
            "value": fmt_currency(lstm_row["test_mae"]) if lstm_row is not None else "N/A",
            "sub": f"sMAPE: {fmt_pct(lstm_row['test_smape'])} (Seasonal Naive outperformed LSTM)" if lstm_row is not None else "",
            "sub_color": "#D97706",
        },
    ]
    if sel_row is not None and selected_model not in ("seasonal_naive", "lstm"):
        kpi_items.append(
            {
                "label": f"{selected_model} 2017 Test MAE",
                "value": fmt_currency(sel_row["test_mae"]),
                "sub": f"RMSE: {fmt_currency(sel_row['test_rmse'])} | sMAPE: {fmt_pct(sel_row['test_smape'])}",
            }
        )
    render_kpi_cards(kpi_items, columns_per_row=3)

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
    st.plotly_chart(
        build_forecast_chart(
            hist_df=hist_df,
            test_pred_df=test_df,
            future_df=future_df,
            selected_model=selected_model,
        ),
        width='stretch',
    )

    t1, t2 = st.columns([2, 3])
    with t1:
        st.markdown("**Hypothetical Future Projections Table**")
        disp_fc = future_df[["forecast_period", "predicted_sales", "model_name", "origin_period", "is_hypothetical_projection"]]
        st.dataframe(disp_fc, width='stretch', hide_index=True)
    with t2:
        if not comp_rolling.empty:
            st.plotly_chart(
                build_grouped_bar_chart(
                    comp_rolling.sort_values("test_mae"),
                    x_col="model_name",
                    y_cols=[("test_mae", "2017 Rolling MAE (USD)"), ("test_rmse", "2017 Rolling RMSE (USD)")],
                    title="2017 Rolling 1-Step Test Error Comparison (Lower is Better)",
                ),
                width='stretch',
            )

    if not comp_rolling.empty:
        with st.expander("Full 2017 Test & Fixed-Origin Metrics Comparison", expanded=False):
            st.markdown("**Rolling 1-Step Evaluation (`n=12` months, 2017)**")
            st.dataframe(comp_rolling, width='stretch', hide_index=True)
            comp_fixed = fc_svc.get_comparison_dataframe("fixed_recursive_3m")
            if not comp_fixed.empty:
                st.markdown("**Fixed-Origin Recursive 3-Month Horizon Evaluation (`2017`)**")
                st.dataframe(comp_fixed, width='stretch', hide_index=True)
