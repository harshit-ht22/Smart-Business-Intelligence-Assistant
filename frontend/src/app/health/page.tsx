"use client";

import { useCallback, useEffect, useState } from "react";
import { CheckCircle2, XCircle, RefreshCw, Sparkles, ShieldCheck, Server } from "lucide-react";
import { api } from "@/lib/api";
import { ColdStartBanner } from "@/components/ColdStartBanner";
import { PageHeader } from "@/components/PageHeader";
import { KPICard } from "@/components/KPICards";

export default function SystemHealthPage() {
  const [data, setData] = useState<Record<string, unknown> | null>(null);
  const [probeResult, setProbeResult] = useState<Record<string, unknown> | null>(null);
  const [probing, setProbing] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadData = useCallback(async () => {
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
  }, []);

  const handleGeminiPing = async () => {
    setProbing(true);
    try {
      const res = await api.probeGemini();
      setProbeResult(res);
      await loadData();
    } catch (err: unknown) {
      setProbeResult({
        status: "ERROR",
        error: err instanceof Error ? err.message : "Ping failed.",
      });
    } finally {
      setProbing(false);
    }
  };

  useEffect(() => {
    loadData();
  }, [loadData]);

  const health = (data?.health as Record<string, unknown>) || {};
  const quota = (data?.gemini_quota as Record<string, unknown>) || {};
  const usedToday = Number(quota.used_today || 0);
  const maxDaily = Number(quota.max_daily_calls || 200);
  const quotaPct = maxDaily > 0 ? Math.min(100, Math.round((usedToday / maxDaily) * 100)) : 0;

  const servicesList = [
    { name: "SQLite Read-Only Database", ready: Boolean(health.database_ready), note: "5 tables, 9,994 line items (?mode=ro)" },
    { name: "SQL Safety Validator", ready: true, note: `SQLGlot AST parser (max rows: ${String(health.sql_max_rows || 1000)})` },
    { name: "LSTM Forecasting Model", ready: Boolean(health.lstm_ready), note: "Keras univariate LSTM (lookback 6)" },
    { name: "1D-CNN Anomaly Autoencoder", ready: Boolean(health.cnn_ready), note: "Keras 1D-CNN causal reconstruction" },
    { name: "ChromaDB RAG Index", ready: Boolean(health.rag_ready), note: `${String(health.rag_chunks || 62)} embedded chunks (CPU MiniLM)` },
    { name: "Gemini Copilot Pipeline", ready: Boolean(health.gemini_configured), note: `Model: ${String(health.gemini_model || "gemini-2.5-flash")} (key hidden)` },
  ];

  const readyCount = servicesList.filter((s) => s.ready).length;

  return (
    <div className="space-y-6">
      <PageHeader
        title="System Health & Diagnostics"
        subtitle="Live readiness inspection of SQLite warehouse, Keras deep learning artifacts, ChromaDB vector index, and Gemini API."
        badge={`${readyCount}/${servicesList.length} Services Ready`}
        badgeTone={readyCount >= 5 ? "emerald" : "amber"}
        actions={
          <>
            <button
              type="button"
              onClick={handleGeminiPing}
              disabled={probing || !health.gemini_configured}
              className="btn-primary"
            >
              <Sparkles className="w-3.5 h-3.5" />
              <span>{probing ? "Testing Gemini..." : "Test Live Gemini Ping"}</span>
            </button>
            <button type="button" onClick={loadData} disabled={loading} className="btn-secondary">
              <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin text-blue-600" : ""}`} />
              <span>Refresh</span>
            </button>
          </>
        }
      />

      <ColdStartBanner error={error} onRetry={loadData} isRetrying={loading} />

      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
        <KPICard
          label="SQLite Warehouse"
          value={health.database_ready ? "READY" : "OFFLINE"}
          subValue="Read-only URI + PRAGMA query_only"
          trend={health.database_ready ? "up" : "down"}
          icon={Server}
          loading={loading && !data}
        />
        <KPICard
          label="RAG Vector Chunks"
          value={String(health.rag_chunks ?? 62)}
          subValue="ChromaDB + all-MiniLM-L6-v2"
          trend="up"
          icon={ShieldCheck}
          loading={loading && !data}
        />
        <KPICard
          label="Gemini API Secret"
          value={health.gemini_configured ? "CONFIGURED" : "FALLBACK ONLY"}
          subValue="Never exposed in client bundle"
          trend={health.gemini_configured ? "up" : "neutral"}
          icon={Sparkles}
          loading={loading && !data}
        />
      </div>

      {probeResult && (
        <div
          className={`p-3.5 rounded-xl border text-xs ${
            probeResult.status === "CONNECTED"
              ? "bg-emerald-50 border-emerald-200 text-emerald-900"
              : "bg-rose-50 border-rose-200 text-rose-900"
          }`}
        >
          <strong>Live Gemini Probe:</strong> Status `{String(probeResult.status)}`{" "}
          {probeResult.latency_ms ? `(${String(probeResult.latency_ms)} ms)` : ""}{" "}
          {probeResult.reply ? `· Reply: "${String(probeResult.reply)}"` : ""}{" "}
          {probeResult.error ? `· ${String(probeResult.error)}` : ""}
        </div>
      )}

      {/* Services Table */}
      <div className="saas-card p-5">
        <h3 className="font-semibold text-slate-900 text-sm mb-3">Backend Component Status</h3>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 text-slate-500 border-y border-slate-200/80 uppercase text-[10px]">
              <tr>
                <th className="p-2.5">Component</th>
                <th className="p-2.5">Status</th>
                <th className="p-2.5">Configuration & Details</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {servicesList.map((svc, i) => (
                <tr key={i} className="hover:bg-slate-50/70">
                  <td className="p-2.5 font-semibold text-slate-900">{svc.name}</td>
                  <td className="p-2.5">
                    {svc.ready ? (
                      <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-emerald-50 border border-emerald-200 text-emerald-700 font-semibold text-[10px]">
                        <CheckCircle2 className="w-3 h-3" />
                        READY
                      </span>
                    ) : (
                      <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-rose-50 border border-rose-200 text-rose-700 font-semibold text-[10px]">
                        <XCircle className="w-3 h-3" />
                        UNAVAILABLE
                      </span>
                    )}
                  </td>
                  <td className="p-2.5 text-slate-600">{svc.note}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Daily Quota Bar */}
      <div className="saas-card p-5 space-y-2.5 text-xs">
        <div className="flex items-center justify-between">
          <h3 className="font-semibold text-slate-900 text-sm">Public Demo Gemini Quota Guard</h3>
          <span className="font-mono font-semibold text-slate-700 tabular-nums">
            {usedToday} / {maxDaily} daily calls
          </span>
        </div>
        <div className="w-full h-2 bg-slate-100 rounded-full overflow-hidden">
          <div className="h-full bg-blue-600 rounded-full transition-all" style={{ width: `${quotaPct}%` }} />
        </div>
        <p className="text-slate-500">
          Protects server-side API quotas in public deployments. Automatic deterministic fallback activates if capped.
        </p>
      </div>
    </div>
  );
}
