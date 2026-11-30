"use client";

import { useState } from "react";
import { SearchCode, Play, AlertCircle } from "lucide-react";
import { api } from "@/lib/api";
import { ColdStartBanner } from "@/components/ColdStartBanner";

export default function InvestigatorPage() {
  const [investigationType, setInvestigationType] = useState("revenue_change");
  const [metric, setMetric] = useState("sales");
  const [startDate, setStartDate] = useState("2017-11-01");
  const [endDate, setEndDate] = useState("2017-11-30");
  const [baselineMethod, setBaselineMethod] = useState("same_period_last_year");
  const [result, setResult] = useState<Record<string, unknown> | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const runInvestigation = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.runInvestigation({
        investigation_type: investigationType,
        metric,
        start_date: startDate,
        end_date: endDate,
        baseline_method: baselineMethod,
        include_rag: true,
        top_n: 8,
      });
      setResult(res);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Investigation failed.");
    } finally {
      setLoading(false);
    }
  };

  const formatCurrency = (val?: number) =>
    val != null ? `$${val.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}` : "$0.00";

  const rankedContributors = (result?.ranked_contributors as Record<string, unknown>) || {};

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold text-slate-900">Intelligent Root Cause Investigator</h1>
        <p className="text-sm text-slate-500 mt-0.5">
          Automated multi-level SQL drill-down engine explaining observed revenue spikes, drops, and profitability issues.
        </p>
      </div>

      <ColdStartBanner error={error} onRetry={runInvestigation} isRetrying={loading} />

      {/* Controls Form */}
      <div className="p-5 bg-white border border-slate-200 rounded-lg shadow-sm space-y-4">
        <h3 className="font-semibold text-slate-900 text-sm">Configure Drill-Down Scope</h3>
        <div className="grid grid-cols-1 md:grid-cols-4 gap-4 text-xs">
          <div>
            <label className="block text-slate-500 font-medium mb-1">Investigation Type</label>
            <select
              value={investigationType}
              onChange={(e) => setInvestigationType(e.target.value)}
              className="w-full bg-slate-50 border border-slate-300 rounded p-2 text-slate-800"
            >
              <option value="revenue_change">Revenue Change</option>
              <option value="revenue_spike">Revenue Spike</option>
              <option value="revenue_drop">Revenue Drop</option>
              <option value="profitability_decline">Profitability Decline</option>
              <option value="category_underperformance">Category Underperformance</option>
            </select>
          </div>
          <div>
            <label className="block text-slate-500 font-medium mb-1">Target Metric</label>
            <select
              value={metric}
              onChange={(e) => setMetric(e.target.value)}
              className="w-full bg-slate-50 border border-slate-300 rounded p-2 text-slate-800"
            >
              <option value="sales">Sales (Revenue)</option>
              <option value="profit">Profit</option>
              <option value="profit_margin_pct">Profit Margin %</option>
            </select>
          </div>
          <div>
            <label className="block text-slate-500 font-medium mb-1">Date Range</label>
            <div className="flex gap-1.5">
              <input
                type="date"
                value={startDate}
                onChange={(e) => setStartDate(e.target.value)}
                className="w-1/2 bg-slate-50 border border-slate-300 rounded p-2 text-slate-800"
              />
              <input
                type="date"
                value={endDate}
                onChange={(e) => setEndDate(e.target.value)}
                className="w-1/2 bg-slate-50 border border-slate-300 rounded p-2 text-slate-800"
              />
            </div>
          </div>
          <div>
            <label className="block text-slate-500 font-medium mb-1">Baseline Comparison</label>
            <select
              value={baselineMethod}
              onChange={(e) => setBaselineMethod(e.target.value)}
              className="w-full bg-slate-50 border border-slate-300 rounded p-2 text-slate-800"
            >
              <option value="same_period_last_year">Same Period Last Year</option>
              <option value="previous_period">Previous Period</option>
              <option value="overall_mean">Overall Historical Mean</option>
            </select>
          </div>
        </div>
        <button
          onClick={runInvestigation}
          disabled={loading}
          className="px-4 py-2 bg-blue-600 hover:bg-blue-700 text-white rounded-md text-xs font-medium transition-colors flex items-center gap-1.5 disabled:opacity-50"
        >
          <Play className="w-3.5 h-3.5" />
          {loading ? "Running SQL Drill-Downs..." : "Execute Investigation"}
        </button>
      </div>

      {/* Investigation Results */}
      {result && (
        <div className="p-5 bg-white border border-slate-200 rounded-lg shadow-sm space-y-4">
          <h3 className="font-semibold text-slate-900 text-sm">Validated Drill-Down Evidence</h3>

          {/* Observed vs Baseline summary */}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs">
            <div className="p-3 bg-slate-50 border border-slate-200 rounded">
              <span className="text-slate-500">Observed Value:</span>
              <p className="font-bold text-slate-900 text-sm mt-0.5">
                {formatCurrency(Number(result.observed_value || 0))}
              </p>
            </div>
            <div className="p-3 bg-slate-50 border border-slate-200 rounded">
              <span className="text-slate-500">Baseline Reference:</span>
              <p className="font-bold text-slate-900 text-sm mt-0.5">
                {formatCurrency(Number(result.baseline_value || 0))}
              </p>
            </div>
            <div className="p-3 bg-slate-50 border border-slate-200 rounded">
              <span className="text-slate-500">Net Deviation:</span>
              <p
                className={`font-bold text-sm mt-0.5 ${
                  Number(result.net_change || 0) >= 0 ? "text-emerald-600" : "text-rose-600"
                }`}
              >
                {formatCurrency(Number(result.net_change || 0))} ({Number(result.percentage_change || 0).toFixed(1)}%)
              </p>
            </div>
          </div>

          {/* Ranked Contributors Table */}
          {Object.entries(rankedContributors).map(([dimension, items]) => {
            const list = Array.isArray(items) ? items : [];
            if (list.length === 0) return null;
            return (
              <div key={dimension} className="mt-4">
                <h4 className="font-semibold text-xs text-slate-700 uppercase tracking-wide mb-2">
                  Primary Contributing {dimension}s
                </h4>
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead className="bg-slate-50 text-slate-600 border-b border-slate-100">
                      <tr>
                        <th className="p-2">Group / Entity</th>
                        <th className="p-2 text-right">Observed</th>
                        <th className="p-2 text-right">Baseline</th>
                        <th className="p-2 text-right">Contribution (Abs)</th>
                        <th className="p-2 text-right">Share of Change</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {list.slice(0, 6).map((item: Record<string, unknown>, i: number) => (
                        <tr key={i} className="hover:bg-slate-50/50">
                          <td className="p-2 font-medium text-slate-800">{String(item.group_label || item.label || "")}</td>
                          <td className="p-2 text-right">{formatCurrency(Number(item.observed_value || 0))}</td>
                          <td className="p-2 text-right">{formatCurrency(Number(item.baseline_value || 0))}</td>
                          <td className="p-2 text-right font-semibold text-blue-700">
                            {formatCurrency(Number(item.contribution_abs || 0))}
                          </td>
                          <td className="p-2 text-right font-medium">
                            {Number(item.share_of_change_pct || 0).toFixed(1)}%
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
