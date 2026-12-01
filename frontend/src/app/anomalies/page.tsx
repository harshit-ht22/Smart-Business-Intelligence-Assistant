"use client";

import { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import { AlertTriangle, Download, RefreshCw, SearchCode } from "lucide-react";
import {
  AreaChart,
  Area,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
} from "recharts";
import { ColdStartBanner } from "@/components/ColdStartBanner";
import { PageHeader } from "@/components/PageHeader";
import { KPICard } from "@/components/KPICards";
import { api } from "@/lib/api";
import { exportToCsv, fmtCompactCurrency, fmtCurrency } from "@/lib/format";
import { AnomalyBundle } from "@/lib/types";

const DETECTOR_LABELS: Record<string, string> = {
  cnn_autoencoder: "1D-CNN Autoencoder",
  seasonal_residual_zscore: "Seasonal Z-Score",
  robust_rolling_zscore: "Robust Z-Score",
};

export default function AnomaliesPage() {
  const [data, setData] = useState<AnomalyBundle | null>(null);
  const [model, setModel] = useState("cnn_autoencoder");
  const [year, setYear] = useState("All");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadData = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const params = year !== "All" ? `start_date=${year}-01-01&end_date=${year}-12-31` : "";
      const res = await api.getAnomalies(model, params);
      setData(res);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Failed to load anomaly detection data.");
    } finally {
      setLoading(false);
    }
  }, [model, year]);

  useEffect(() => {
    loadData();
  }, [loadData]);

  // Sample series for responsive chart display
  const chartSeries = (data?.scored_series || []).filter((_, i, arr) =>
    arr.length > 260 ? i % 3 === 0 || arr[i].is_anomaly : true
  );

  return (
    <div className="space-y-6">
      <PageHeader
        title="Anomaly Detection Monitor"
        subtitle="Causal 1D-CNN autoencoder reconstruction errors benchmarked against statistical rolling Z-score baselines."
        badge="Synthetic Labelled Eval"
        badgeTone="amber"
        actions={
          <>
            <button
              type="button"
              disabled={!data?.flagged_anomalies?.length}
              onClick={() =>
                data?.flagged_anomalies &&
                exportToCsv(
                  `smartbi_anomalies_${model}.csv`,
                  data.flagged_anomalies as unknown as Array<Record<string, unknown>>
                )
              }
              className="btn-secondary"
            >
              <Download className="w-3.5 h-3.5" />
              <span>Export Flags CSV</span>
            </button>
            <button type="button" onClick={loadData} disabled={loading} className="btn-secondary">
              <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin text-blue-600" : ""}`} />
              <span>Refresh</span>
            </button>
          </>
        }
      />

      {/* Detector & Year Switcher Toolbar */}
      <div className="saas-card p-3 sm:px-4 flex flex-wrap items-center justify-between gap-4">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs font-semibold text-slate-500 mr-1">Detector:</span>
          <div className="inline-flex flex-wrap rounded-lg bg-slate-100 p-0.5 border border-slate-200/80">
            {["cnn_autoencoder", "seasonal_residual_zscore", "robust_rolling_zscore"].map((m) => (
              <button
                key={m}
                type="button"
                onClick={() => setModel(m)}
                className={`px-3 py-1.5 rounded-md text-xs font-semibold transition-all ${
                  model === m ? "bg-white text-slate-900 shadow-sm" : "text-slate-500 hover:text-slate-800"
                }`}
              >
                {DETECTOR_LABELS[m] || m}
              </button>
            ))}
          </div>
        </div>

        <div className="flex items-center gap-2">
          <span className="text-xs font-semibold text-slate-500">Range:</span>
          <div className="inline-flex rounded-lg bg-slate-100 p-0.5 border border-slate-200/80">
            {["All", "2014", "2015", "2016", "2017"].map((yr) => (
              <button
                key={yr}
                type="button"
                onClick={() => setYear(yr)}
                className={`px-2.5 py-1 rounded-md text-[11px] font-semibold transition-all ${
                  year === yr ? "bg-white text-slate-900 shadow-sm" : "text-slate-500 hover:text-slate-800"
                }`}
              >
                {yr}
              </button>
            ))}
          </div>
        </div>
      </div>

      <ColdStartBanner error={error} onRetry={loadData} isRetrying={loading} />

      <div className="p-3.5 bg-amber-50/80 border border-amber-200 rounded-xl text-xs text-amber-900 flex items-start gap-2.5">
        <AlertTriangle className="w-4 h-4 text-amber-600 shrink-0 mt-0.5" />
        <div>
          <strong>Academic Evaluation Honesty:</strong> {data?.synthetic_note}
        </div>
      </div>

      {/* Summary KPI Row */}
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
        <KPICard
          label="Scored Calendar Days"
          value={data?.n_scored_days?.toLocaleString() || "0"}
          subValue="Causal trailing window scoring"
          loading={loading && !data}
        />
        <KPICard
          label="Flagged Candidates"
          value={data?.n_potential_anomalies?.toLocaleString() || "0"}
          subValue="Unconfirmed statistical/neural spikes"
          trend="down"
          loading={loading && !data}
        />
        <KPICard
          label="Active Detector"
          value={DETECTOR_LABELS[data?.selected_model || model] || model}
          subValue={`Recommended: ${data?.recommended_model || "cnn_autoencoder"}`}
          loading={loading && !data}
        />
      </div>

      {/* Daily Sales Timeline */}
      <div className="saas-card p-5">
        <h3 className="font-semibold text-slate-900 text-sm mb-1">Daily Revenue Series ({year})</h3>
        <p className="text-xs text-slate-500 mb-4">Click Investigate on any candidate below to drill down via SQLite</p>
        <div className="h-64 w-full">
          {chartSeries.length > 0 ? (
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={chartSeries}>
                <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                <XAxis dataKey="order_date" stroke="#94a3b8" fontSize={10} />
                <YAxis stroke="#94a3b8" fontSize={11} tickFormatter={(v) => fmtCompactCurrency(v)} />
                <Tooltip
                  formatter={(v: number) => [fmtCurrency(v), "Actual Sales"]}
                  contentStyle={{
                    backgroundColor: "#ffffff",
                    borderColor: "#e2e8f0",
                    borderRadius: "8px",
                    fontSize: "12px",
                  }}
                />
                <Area type="monotone" dataKey="actual_sales" stroke="#2563eb" fill="#dbeafe" strokeWidth={1.5} />
              </AreaChart>
            </ResponsiveContainer>
          ) : (
            <div className="flex items-center justify-center h-full text-slate-400 text-xs">
              {loading ? "Scoring daily observations..." : "No observations found."}
            </div>
          )}
        </div>
      </div>

      {/* Flagged Candidates Table with One-Click Investigator Link */}
      <div className="saas-card p-5">
        <div className="flex items-center justify-between mb-3">
          <div>
            <h3 className="font-semibold text-slate-900 text-sm">Top Potential Anomaly Days</h3>
            <p className="text-[11px] text-slate-500">Sorted descending by anomaly score</p>
          </div>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 text-slate-500 border-y border-slate-200/80 uppercase text-[10px]">
              <tr>
                <th className="p-2.5">Date</th>
                <th className="p-2.5 text-right">Actual Sales</th>
                <th className="p-2.5 text-right">Anomaly Score</th>
                <th className="p-2.5 text-right">Threshold</th>
                <th className="p-2.5">Severity</th>
                <th className="p-2.5 text-right">SQL Drill-Down</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 tabular-nums">
              {data?.flagged_anomalies?.slice(0, 15).map((a, idx) => (
                <tr key={idx} className="hover:bg-slate-50/70">
                  <td className="p-2.5 font-semibold text-slate-900">{a.order_date}</td>
                  <td className="p-2.5 text-right font-semibold">{fmtCurrency(a.actual_sales)}</td>
                  <td className="p-2.5 text-right font-mono text-slate-600">{a.anomaly_score.toFixed(4)}</td>
                  <td className="p-2.5 text-right font-mono text-slate-400">{a.threshold.toFixed(4)}</td>
                  <td className="p-2.5">
                    <span
                      className={`px-2 py-0.5 rounded-full text-[10px] font-semibold border ${
                        a.severity === "high" || a.severity === "critical"
                          ? "bg-rose-50 text-rose-700 border-rose-200"
                          : a.severity === "medium"
                          ? "bg-amber-50 text-amber-800 border-amber-200"
                          : "bg-slate-100 text-slate-700 border-slate-200"
                      }`}
                    >
                      {a.severity.toUpperCase()}
                    </span>
                  </td>
                  <td className="p-2.5 text-right">
                    <Link
                      href={`/investigator?start_date=${a.order_date}&end_date=${a.order_date}&type=anomaly_day`}
                      className="inline-flex items-center gap-1 text-[11px] font-semibold text-blue-600 hover:text-blue-800 bg-blue-50 hover:bg-blue-100 px-2.5 py-1 rounded-md transition-colors"
                    >
                      <SearchCode className="w-3 h-3" />
                      Investigate →
                    </Link>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
