"use client";

import { useCallback, useEffect, useState } from "react";
import { Download, RefreshCw, TrendingUp } from "lucide-react";
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Legend,
} from "recharts";
import { ColdStartBanner } from "@/components/ColdStartBanner";
import { PageHeader } from "@/components/PageHeader";
import { api } from "@/lib/api";
import { exportToCsv, fmtCompactCurrency, fmtCurrency } from "@/lib/format";
import { ForecastingBundle } from "@/lib/types";

const MODEL_LABELS: Record<string, string> = {
  lstm: "LSTM Neural Net",
  seasonal_naive: "Seasonal Naive",
  simple_exponential_smoothing: "Exp Smoothing",
};

export default function ForecastingPage() {
  const [data, setData] = useState<ForecastingBundle | null>(null);
  const [model, setModel] = useState("seasonal_naive");
  const [horizon, setHorizon] = useState(6);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadData = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.getForecasting(model, horizon);
      setData(res);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Failed to load forecast data.");
    } finally {
      setLoading(false);
    }
  }, [model, horizon]);

  useEffect(() => {
    loadData();
  }, [loadData]);

  const chartData = [
    ...(data?.historical_series?.slice(-12).map((h) => ({
      period: h.year_month,
      actual: h.sales,
      forecast: null,
    })) || []),
    ...(data?.forecast_series?.map((f) => ({
      period: f.forecast_period,
      actual: null,
      forecast: f.predicted_sales,
    })) || []),
  ];

  const comparison =
    (data?.evaluation_metrics?.rolling_one_step_comparison as Array<Record<string, unknown>>) || [];

  return (
    <div className="space-y-6">
      <PageHeader
        title="Sales Forecasting Engine"
        subtitle="Chronological Keras LSTM deep learning compared honestly against statistical baselines without data leakage."
        badge={`Recommended: ${data?.recommended_model || "seasonal_naive"}`}
        badgeTone="blue"
        actions={
          <>
            <button
              type="button"
              disabled={!data?.forecast_series?.length}
              onClick={() =>
                data?.forecast_series &&
                exportToCsv(
                  `smartbi_forecast_${model}_${horizon}m.csv`,
                  data.forecast_series as unknown as Array<Record<string, unknown>>
                )
              }
              className="btn-secondary"
            >
              <Download className="w-3.5 h-3.5" />
              <span>Export Forecast CSV</span>
            </button>
            <button type="button" onClick={loadData} disabled={loading} className="btn-secondary">
              <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin text-blue-600" : ""}`} />
              <span>Refresh</span>
            </button>
          </>
        }
      />

      {/* Interactive Controls Toolbar */}
      <div className="saas-card p-3 sm:px-4 flex flex-wrap items-center justify-between gap-4">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs font-semibold text-slate-500 mr-1">Model:</span>
          <div className="inline-flex flex-wrap rounded-lg bg-slate-100 p-0.5 border border-slate-200/80">
            {["seasonal_naive", "lstm", "simple_exponential_smoothing"].map((m) => (
              <button
                key={m}
                type="button"
                onClick={() => setModel(m)}
                className={`px-3 py-1.5 rounded-md text-xs font-semibold transition-all ${
                  model === m ? "bg-white text-slate-900 shadow-sm" : "text-slate-500 hover:text-slate-800"
                }`}
              >
                {MODEL_LABELS[m] || m}
              </button>
            ))}
          </div>
        </div>

        <div className="flex items-center gap-2">
          <span className="text-xs font-semibold text-slate-500">Horizon:</span>
          <div className="inline-flex rounded-lg bg-slate-100 p-0.5 border border-slate-200/80">
            {[3, 6, 12].map((h) => (
              <button
                key={h}
                type="button"
                onClick={() => setHorizon(h)}
                className={`px-3 py-1.5 rounded-md text-xs font-semibold transition-all ${
                  horizon === h ? "bg-white text-slate-900 shadow-sm" : "text-slate-500 hover:text-slate-800"
                }`}
              >
                {h}M
              </button>
            ))}
          </div>
        </div>
      </div>

      <ColdStartBanner error={error} onRetry={loadData} isRetrying={loading} />

      <div className="p-3.5 bg-blue-50/80 border border-blue-200 rounded-xl text-xs text-blue-900 flex items-start gap-2.5">
        <TrendingUp className="w-4 h-4 text-blue-600 shrink-0 mt-0.5" />
        <div>
          <strong>Honest Model Evaluation:</strong> {data?.recommendation_reason || "Seasonal Naive is recommended by lowest 2016 validation MAE on this 48-month series; LSTM predictions remain selectable for comparison."} Future values are hypothetical projections, not database facts.
        </div>
      </div>

      {/* Combined Forecast Line Chart */}
      <div className="saas-card p-5">
        <div className="flex items-center justify-between mb-4">
          <div>
            <h3 className="font-semibold text-slate-900 text-sm">
              Trailing 12 Months Actuals vs {horizon}-Month Projection ({MODEL_LABELS[model] || model})
            </h3>
            <p className="text-xs text-slate-500">Origin: 2017-12 · Monthly USD totals</p>
          </div>
        </div>
        <div className="h-72 w-full">
          {chartData.length > 0 ? (
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={chartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                <XAxis dataKey="period" stroke="#64748b" fontSize={11} />
                <YAxis stroke="#94a3b8" fontSize={11} tickFormatter={(val) => fmtCompactCurrency(val)} />
                <Tooltip
                  formatter={(val: number) => [val != null ? fmtCurrency(val) : "-", ""]}
                  contentStyle={{
                    backgroundColor: "#ffffff",
                    borderColor: "#e2e8f0",
                    borderRadius: "8px",
                    fontSize: "12px",
                  }}
                />
                <Legend wrapperStyle={{ fontSize: "12px" }} />
                <Line
                  type="monotone"
                  dataKey="actual"
                  stroke="#2563eb"
                  strokeWidth={2.2}
                  name="Historical Actuals"
                  dot={{ r: 3 }}
                />
                <Line
                  type="monotone"
                  dataKey="forecast"
                  stroke="#d97706"
                  strokeWidth={2.2}
                  strokeDasharray="5 4"
                  name="Hypothetical Projection"
                  dot={{ r: 4 }}
                />
              </LineChart>
            </ResponsiveContainer>
          ) : (
            <div className="flex items-center justify-center h-full text-slate-400 text-xs">
              {loading ? "Computing projections..." : "No series data."}
            </div>
          )}
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Multi-Step Projection Table */}
        <div className="saas-card p-5">
          <h3 className="font-semibold text-slate-900 text-sm mb-3">Multi-Step Projection Schedule</h3>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 text-slate-500 border-y border-slate-200/80 uppercase text-[10px]">
                <tr>
                  <th className="p-2.5">Step</th>
                  <th className="p-2.5">Forecast Period</th>
                  <th className="p-2.5">Model</th>
                  <th className="p-2.5 text-right">Projected Sales</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 tabular-nums">
                {data?.forecast_series?.map((f) => (
                  <tr key={f.step} className="hover:bg-slate-50/70">
                    <td className="p-2.5 font-medium text-slate-500">+{f.step}M</td>
                    <td className="p-2.5 font-semibold text-slate-900">{f.forecast_period}</td>
                    <td className="p-2.5 text-slate-500">{f.model_name}</td>
                    <td className="p-2.5 text-right font-semibold text-amber-700">{fmtCurrency(f.predicted_sales)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* Honest Rolling 1-Step Backtest Comparison */}
        <div className="saas-card p-5">
          <h3 className="font-semibold text-slate-900 text-sm mb-1">2017 Hold-Out Test Comparison</h3>
          <p className="text-[11px] text-slate-500 mb-3">Rolling 1-step chronological backtest (n=12 months)</p>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 text-slate-500 border-y border-slate-200/80 uppercase text-[10px]">
                <tr>
                  <th className="p-2.5">Model</th>
                  <th className="p-2.5 text-right">Val MAE</th>
                  <th className="p-2.5 text-right">Test MAE</th>
                  <th className="p-2.5 text-right">Test sMAPE</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 tabular-nums">
                {comparison.map((row, idx) => {
                  const name = String(row.model_name || "");
                  const isRec = name === data?.recommended_model;
                  return (
                    <tr key={idx} className={isRec ? "bg-blue-50/50" : "hover:bg-slate-50/70"}>
                      <td className="p-2.5 font-medium text-slate-900">
                        {name}
                        {isRec && (
                          <span className="ml-1.5 text-[10px] px-1.5 py-0.5 rounded bg-blue-100 text-blue-700 font-semibold">
                            Best Val
                          </span>
                        )}
                      </td>
                      <td className="p-2.5 text-right">{fmtCurrency(Number(row.validation_mae || 0))}</td>
                      <td className="p-2.5 text-right font-semibold">{fmtCurrency(Number(row.test_mae || 0))}</td>
                      <td className="p-2.5 text-right">{Number(row.test_smape || 0).toFixed(2)}%</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
}
