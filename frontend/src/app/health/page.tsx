"use client";

import { useEffect, useState } from "react";
import { Activity, ShieldCheck, CheckCircle2, XCircle } from "lucide-react";
import { api } from "@/lib/api";
import { ColdStartBanner } from "@/components/ColdStartBanner";

export default function SystemHealthPage() {
  const [data, setData] = useState<Record<string, unknown> | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadData = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.getSystemHealthDetails();
      setData(res);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Failed to load system diagnostics.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadData();
  }, []);

  const health = (data?.health as Record<string, unknown>) || {};
  const quota = (data?.gemini_quota as Record<string, unknown>) || {};

  const servicesList = [
    { name: "SQLite Read-Only Database", ready: Boolean(health.database_ready), note: "5 tables, 9,994 line items (?mode=ro)" },
    { name: "SQL Safety Validator", ready: true, note: `SQLGlot AST parser (max rows: ${String(health.sql_max_rows || 1000)})` },
    { name: "LSTM Forecasting Model", ready: Boolean(health.lstm_ready), note: "Keras univariate LSTM (lookback 6)" },
    { name: "1D-CNN Anomaly Autoencoder", ready: Boolean(health.cnn_ready), note: "Keras 1D-CNN causal reconstruction" },
    { name: "ChromaDB RAG Index", ready: Boolean(health.rag_ready), note: `${String(health.rag_chunks || 62)} embedded chunks (CPU MiniLM)` },
    { name: "Gemini Copilot Pipeline", ready: Boolean(health.gemini_configured), note: `Model: ${String(health.gemini_model || "gemini-2.5-flash")}` },
  ];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold text-slate-900">System Health & Diagnostics</h1>
        <p className="text-sm text-slate-500 mt-0.5">
          Live inspection of database status, machine learning model weights, and ChromaDB vector store.
        </p>
      </div>

      <ColdStartBanner error={error} onRetry={loadData} isRetrying={loading} />

      {/* Services Status Table */}
      <div className="p-5 bg-white border border-slate-200 rounded-lg shadow-sm">
        <h3 className="font-semibold text-slate-900 text-sm mb-3">Backend Component Health</h3>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 text-slate-600 border-b border-slate-100">
              <tr>
                <th className="p-2.5">Component</th>
                <th className="p-2.5">Status</th>
                <th className="p-2.5">Configuration & Details</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {servicesList.map((svc, i) => (
                <tr key={i} className="hover:bg-slate-50/50">
                  <td className="p-2.5 font-medium text-slate-900">{svc.name}</td>
                  <td className="p-2.5">
                    {svc.ready ? (
                      <span className="inline-flex items-center gap-1 text-emerald-700 font-semibold">
                        <CheckCircle2 className="w-3.5 h-3.5" />
                        READY
                      </span>
                    ) : (
                      <span className="inline-flex items-center gap-1 text-rose-700 font-semibold">
                        <XCircle className="w-3.5 h-3.5" />
                        UNAVAILABLE
                      </span>
                    )}
                  </td>
                  <td className="p-2.5 text-slate-500">{svc.note}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Daily Quota Card */}
      {Boolean(quota.max_daily_calls) && (
        <div className="p-5 bg-white border border-slate-200 rounded-lg shadow-sm text-xs space-y-1">
          <h3 className="font-semibold text-slate-900 text-sm">Public Demo Quota Guard</h3>
          <p className="text-slate-500">
            Calls used today: <span className="font-semibold text-slate-800">{String(quota.used_today)}</span> /{" "}
            {String(quota.max_daily_calls)} daily limit.
          </p>
          <p className="text-slate-400">Protects free-tier API quotas. Deterministic fallback active if capped.</p>
        </div>
      )}
    </div>
  );
}
