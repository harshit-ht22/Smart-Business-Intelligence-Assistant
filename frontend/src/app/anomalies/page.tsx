"use client";

import { useEffect, useState } from "react";
import { KPICard } from "@/components/KPICards";
import { ColdStartBanner } from "@/components/ColdStartBanner";
import { api } from "@/lib/api";
import { AnomalyBundle } from "@/lib/types";

export default function AnomaliesPage() {
  const [data, setData] = useState<AnomalyBundle | null>(null);
  const [model, setModel] = useState("cnn_autoencoder");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadData = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.getAnomalies(model);
      setData(res);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Failed to load anomaly detection data.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadData();
  }, [model]);

  const formatCurrency = (val?: number) =>
    val != null ? `$${val.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}` : "$0.00";

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-bold text-slate-900">Anomaly Detection Monitor</h1>
          <p className="text-sm text-slate-500 mt-0.5">
            1D-CNN Autoencoder reconstruction vs Statistical Z-Score / STL Residuals.
          </p>
        </div>
        <select
          value={model}
          onChange={(e) => setModel(e.target.value)}
          className="text-xs bg-white border border-slate-300 rounded-md px-3 py-1.5 font-medium text-slate-700"
        >
          <option value="cnn_autoencoder">1D-CNN Autoencoder</option>
          <option value="seasonal_residual_zscore">Seasonal Residual Z-Score</option>
          <option value="robust_rolling_zscore">Robust Rolling Z-Score</option>
        </select>
      </div>

      <ColdStartBanner error={error} onRetry={loadData} isRetrying={loading} />

      <div className="p-3 bg-amber-50 border border-amber-200 rounded-lg text-xs text-amber-900">
        <strong>Academic Evaluation Honesty:</strong> Superstore has no ground-truth anomaly labels. Anomaly precision/recall benchmarks were evaluated on synthetically injected anomalies. Historical flags are unconfirmed candidates requiring SQL verification.
      </div>

      {/* Flagged Candidates Table */}
      <div className="p-5 bg-white border border-slate-200 rounded-lg shadow-sm">
        <div className="flex items-center justify-between mb-3">
          <h3 className="font-semibold text-slate-900 text-sm">Potential Historical Anomaly Flags</h3>
          <span className="text-xs text-slate-500">
            {data?.n_potential_anomalies || 0} flagged of {data?.n_scored_days || 0} days
          </span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 text-slate-600 border-b border-slate-100">
              <tr>
                <th className="p-2.5">Date</th>
                <th className="p-2.5 text-right">Actual Sales</th>
                <th className="p-2.5 text-right">Anomaly Score</th>
                <th className="p-2.5 text-right">Threshold</th>
                <th className="p-2.5">Severity</th>
                <th className="p-2.5">Model</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {data?.flagged_anomalies?.slice(0, 15).map((a, idx) => (
                <tr key={idx} className="hover:bg-slate-50/50">
                  <td className="p-2.5 font-semibold text-slate-900">{a.order_date}</td>
                  <td className="p-2.5 text-right font-medium">{formatCurrency(a.actual_sales)}</td>
                  <td className="p-2.5 text-right font-mono text-slate-600">{a.anomaly_score.toFixed(4)}</td>
                  <td className="p-2.5 text-right font-mono text-slate-400">{a.threshold.toFixed(4)}</td>
                  <td className="p-2.5">
                    <span
                      className={`px-2 py-0.5 rounded text-[10px] font-semibold ${
                        a.severity === "high" || a.severity === "critical"
                          ? "bg-rose-100 text-rose-800"
                          : a.severity === "medium"
                          ? "bg-amber-100 text-amber-800"
                          : "bg-slate-100 text-slate-800"
                      }`}
                    >
                      {a.severity.toUpperCase()}
                    </span>
                  </td>
                  <td className="p-2.5 text-slate-500">{a.model_name}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
