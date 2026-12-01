"use client";

import { Suspense, useCallback, useEffect, useState } from "react";
import { useSearchParams } from "next/navigation";
import { Play, Sparkles, Database } from "lucide-react";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Cell,
} from "recharts";
import { api } from "@/lib/api";
import { fmtCompactCurrency, fmtCurrency } from "@/lib/format";
import { ColdStartBanner } from "@/components/ColdStartBanner";
import { PageHeader } from "@/components/PageHeader";

const PRESETS = [
  {
    label: "Nov 2017 Revenue Spike",
    type: "revenue_spike",
    metric: "sales",
    start: "2017-11-01",
    end: "2017-11-30",
    baseline: "same_period_last_year",
  },
  {
    label: "2014-03-18 Top Anomaly Day",
    type: "anomaly_day",
    metric: "sales",
    start: "2014-03-18",
    end: "2014-03-18",
    baseline: "trailing_median",
  },
  {
    label: "2017 vs 2016 YoY Growth",
    type: "revenue_change",
    metric: "sales",
    start: "2017-01-01",
    end: "2017-12-31",
    baseline: "same_period_last_year",
  },
  {
    label: "2017 Profitability Check",
    type: "profitability_decline",
    metric: "profit",
    start: "2017-01-01",
    end: "2017-12-31",
    baseline: "previous_period",
  },
];

function InvestigatorInner() {
  const searchParams = useSearchParams();
  const initialStart = searchParams.get("start_date") || "2017-11-01";
  const initialEnd = searchParams.get("end_date") || "2017-11-30";
  const initialType = searchParams.get("type") || "revenue_change";

  const [investigationType, setInvestigationType] = useState(initialType);
  const [metric, setMetric] = useState("sales");
  const [startDate, setStartDate] = useState(initialStart);
  const [endDate, setEndDate] = useState(initialEnd);
  const [baselineMethod, setBaselineMethod] = useState(
    initialType === "anomaly_day" ? "trailing_median" : "same_period_last_year"
  );
  const [result, setResult] = useState<Record<string, unknown> | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const executeQuery = useCallback(
    async (cfg: { type: string; metric: string; start: string; end: string; baseline: string }) => {
      setLoading(true);
      setError(null);
      try {
        const res = await api.runInvestigation({
          investigation_type: cfg.type,
          metric: cfg.metric,
          start_date: cfg.start,
          end_date: cfg.end,
          baseline_method: cfg.baseline,
          include_rag: true,
          top_n: 8,
        });
        setResult(res);
      } catch (err: unknown) {
        setError(err instanceof Error ? err.message : "Investigation failed.");
      } finally {
        setLoading(false);
      }
    },
    []
  );

  useEffect(() => {
    if (searchParams.get("start_date")) {
      executeQuery({
        type: initialType,
        metric: "sales",
        start: initialStart,
        end: initialEnd,
        baseline: initialType === "anomaly_day" ? "trailing_median" : "same_period_last_year",
      });
    }
  }, [searchParams, initialStart, initialEnd, initialType, executeQuery]);

  const rankedContributors = (result?.ranked_contributors as Record<string, unknown>) || {};
  const categoryItems = Array.isArray(rankedContributors.category)
    ? (rankedContributors.category as Array<Record<string, unknown>>)
    : [];

  return (
    <div className="space-y-6">
      <PageHeader
        title="Root Cause Investigator"
        subtitle="Automated multi-level SQL drill-down engine quantifying dimensional contributions against verified baselines."
        badge="SQL Drill-Down"
        badgeTone="blue"
      />

      {/* Quick Scenario Presets */}
      <div className="saas-card p-3 sm:px-4">
        <div className="flex items-center gap-1.5 text-[11px] font-semibold text-slate-400 uppercase tracking-wider mb-2">
          <Sparkles className="w-3.5 h-3.5 text-blue-600" />
          <span>One-Click Demo Presets</span>
        </div>
        <div className="flex flex-wrap gap-2">
          {PRESETS.map((p, i) => (
            <button
              key={i}
              type="button"
              disabled={loading}
              onClick={() => {
                setInvestigationType(p.type);
                setMetric(p.metric);
                setStartDate(p.start);
                setEndDate(p.end);
                setBaselineMethod(p.baseline);
                executeQuery(p);
              }}
              className="btn-secondary hover:border-blue-300 hover:text-blue-700 hover:bg-blue-50"
            >
              {p.label}
            </button>
          ))}
        </div>
      </div>

      <ColdStartBanner
        error={error}
        onRetry={() =>
          executeQuery({
            type: investigationType,
            metric,
            start: startDate,
            end: endDate,
            baseline: baselineMethod,
          })
        }
        isRetrying={loading}
      />

      {/* Drill-Down Config Form */}
      <div className="saas-card p-5 space-y-4">
        <h3 className="font-semibold text-slate-900 text-sm">Configure Drill-Down Parameters</h3>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 text-xs">
          <div>
            <label className="block text-slate-500 font-semibold mb-1">Investigation Type</label>
            <select
              value={investigationType}
              onChange={(e) => setInvestigationType(e.target.value)}
              className="w-full input-select"
            >
              <option value="revenue_change">Revenue Change</option>
              <option value="revenue_spike">Revenue Spike</option>
              <option value="revenue_drop">Revenue Drop</option>
              <option value="profitability_decline">Profitability Decline</option>
              <option value="anomaly_day">Anomaly Day Drill-Down</option>
              <option value="category_underperformance">Category Underperformance</option>
            </select>
          </div>
          <div>
            <label className="block text-slate-500 font-semibold mb-1">Target Metric</label>
            <select value={metric} onChange={(e) => setMetric(e.target.value)} className="w-full input-select">
              <option value="sales">Sales (Revenue)</option>
              <option value="profit">Profit</option>
              <option value="profit_margin_pct">Profit Margin %</option>
            </select>
          </div>
          <div>
            <label className="block text-slate-500 font-semibold mb-1">Target Date Window</label>
            <div className="flex gap-1.5">
              <input
                type="date"
                value={startDate}
                onChange={(e) => setStartDate(e.target.value)}
                className="w-1/2 input-select"
              />
              <input
                type="date"
                value={endDate}
                onChange={(e) => setEndDate(e.target.value)}
                className="w-1/2 input-select"
              />
            </div>
          </div>
          <div>
            <label className="block text-slate-500 font-semibold mb-1">Baseline Comparison</label>
            <select
              value={baselineMethod}
              onChange={(e) => setBaselineMethod(e.target.value)}
              className="w-full input-select"
            >
              <option value="same_period_last_year">Same Period Last Year</option>
              <option value="previous_period">Previous Period</option>
              <option value="trailing_median">Trailing Median</option>
              <option value="overall_mean">Overall Historical Mean</option>
            </select>
          </div>
        </div>
        <button
          type="button"
          onClick={() =>
            executeQuery({
              type: investigationType,
              metric,
              start: startDate,
              end: endDate,
              baseline: baselineMethod,
            })
          }
          disabled={loading}
          className="btn-primary"
        >
          <Play className="w-3.5 h-3.5" />
          <span>{loading ? "Running Validated SQL Drill-Downs..." : "Execute Investigation"}</span>
        </button>
      </div>

      {/* Results View */}
      {result && (
        <div className="space-y-6">
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4 tabular-nums">
            <div className="saas-card p-4">
              <span className="text-[11px] font-semibold uppercase text-slate-400">Observed SQLite Value</span>
              <p className="font-bold text-slate-900 text-xl mt-1">{fmtCurrency(Number(result.observed_value || 0))}</p>
            </div>
            <div className="saas-card p-4">
              <span className="text-[11px] font-semibold uppercase text-slate-400">Baseline Reference</span>
              <p className="font-bold text-slate-900 text-xl mt-1">{fmtCurrency(Number(result.baseline_value || 0))}</p>
            </div>
            <div className="saas-card p-4">
              <span className="text-[11px] font-semibold uppercase text-slate-400">Net Variance vs Baseline</span>
              <p
                className={`font-bold text-xl mt-1 ${
                  Number(result.net_change || 0) >= 0 ? "text-emerald-600" : "text-rose-600"
                }`}
              >
                {fmtCurrency(Number(result.net_change || 0))} ({Number(result.percentage_change || 0).toFixed(1)}%)
              </p>
            </div>
          </div>

          {categoryItems.length > 0 && (
            <div className="saas-card p-5">
              <h3 className="font-semibold text-slate-900 text-sm mb-3">Category Contribution Impact</h3>
              <div className="h-52 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={categoryItems} layout="vertical" margin={{ left: 20 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                    <XAxis type="number" stroke="#94a3b8" fontSize={11} tickFormatter={(v) => fmtCompactCurrency(v)} />
                    <YAxis type="category" dataKey="group_label" stroke="#64748b" fontSize={11} width={110} />
                    <Tooltip formatter={(v: number) => [fmtCurrency(v), "Contribution"]} />
                    <Bar dataKey="contribution_abs" radius={[0, 4, 4, 0]}>
                      {categoryItems.map((c, idx) => (
                        <Cell key={idx} fill={Number(c.contribution_abs || 0) >= 0 ? "#2563eb" : "#e11d48"} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}

          <div className="saas-card p-5 space-y-5">
            <div className="flex items-center gap-2 text-sm font-semibold text-slate-900">
              <Database className="w-4 h-4 text-blue-600" />
              <span>Ranked Dimensional Contributors</span>
            </div>
            {Object.entries(rankedContributors).map(([dimension, items]) => {
              const list = Array.isArray(items) ? items : [];
              if (list.length === 0) return null;
              return (
                <div key={dimension}>
                  <h4 className="font-semibold text-[11px] text-slate-500 uppercase tracking-wider mb-2">
                    By {dimension}
                  </h4>
                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-xs">
                      <thead className="bg-slate-50 text-slate-500 border-y border-slate-200/80 uppercase text-[10px]">
                        <tr>
                          <th className="p-2.5">Entity</th>
                          <th className="p-2.5 text-right">Observed</th>
                          <th className="p-2.5 text-right">Baseline</th>
                          <th className="p-2.5 text-right">Variance</th>
                          <th className="p-2.5 text-right">Share of Change</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100 tabular-nums">
                        {list.slice(0, 6).map((item: Record<string, unknown>, i: number) => (
                          <tr key={i} className="hover:bg-slate-50/70">
                            <td className="p-2.5 font-semibold text-slate-900">
                              {String(item.group_label || item.label || "")}
                            </td>
                            <td className="p-2.5 text-right">{fmtCurrency(Number(item.observed_value || 0))}</td>
                            <td className="p-2.5 text-right text-slate-500">
                              {fmtCurrency(Number(item.baseline_value || 0))}
                            </td>
                            <td
                              className={`p-2.5 text-right font-semibold ${
                                Number(item.contribution_abs || 0) >= 0 ? "text-emerald-600" : "text-rose-600"
                              }`}
                            >
                              {fmtCurrency(Number(item.contribution_abs || 0))}
                            </td>
                            <td className="p-2.5 text-right font-medium">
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
        </div>
      )}
    </div>
  );
}

export default function InvestigatorPage() {
  return (
    <Suspense fallback={<div className="text-xs text-slate-400 p-6">Loading investigator workspace...</div>}>
      <InvestigatorInner />
    </Suspense>
  );
}
