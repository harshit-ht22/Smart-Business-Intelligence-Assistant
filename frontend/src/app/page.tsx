"use client";

import { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import {
  DollarSign,
  TrendingUp,
  ShoppingBag,
  Layers,
  Download,
  Sparkles,
  ArrowRight,
  AlertTriangle,
  Activity,
} from "lucide-react";
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  BarChart,
  Bar,
  Legend,
  Cell,
} from "recharts";
import { KPICard } from "@/components/KPICards";
import { ColdStartBanner } from "@/components/ColdStartBanner";
import { PageHeader } from "@/components/PageHeader";
import {
  AnalyticsFilterState,
  FilterBar,
  buildFilterQueryString,
} from "@/components/FilterBar";
import { api } from "@/lib/api";
import { exportToCsv, fmtCompactCurrency, fmtCurrency, fmtPct } from "@/lib/format";
import { OverviewBundle } from "@/lib/types";

const DEFAULT_FILTERS: AnalyticsFilterState = {
  year: "All",
  category: "All",
  region: "All",
  segment: "All",
};

const CATEGORY_COLORS: Record<string, string> = {
  Technology: "#2563eb",
  Furniture: "#4f46e5",
  "Office Supplies": "#0d9488",
};

export default function OverviewPage() {
  const [filters, setFilters] = useState<AnalyticsFilterState>(DEFAULT_FILTERS);
  const [data, setData] = useState<OverviewBundle | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadData = useCallback(async (activeFilters: AnalyticsFilterState) => {
    setLoading(true);
    setError(null);
    try {
      const qs = buildFilterQueryString(activeFilters);
      const res = await api.getOverview(qs);
      setData(res);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Failed to load overview data.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadData(filters);
  }, [filters, loadData]);

  return (
    <div className="space-y-6">
      <PageHeader
        title="Executive Overview"
        subtitle="Verified company performance metrics aggregated live from the normalized SQLite warehouse (2014–2017)."
        badge="SQLite Verified"
        badgeTone="emerald"
        actions={
          <>
            <button
              type="button"
              disabled={!data?.monthly_trends?.length}
              onClick={() =>
                data?.monthly_trends &&
                exportToCsv("smartbi_monthly_trends.csv", data.monthly_trends as unknown as Array<Record<string, unknown>>)
              }
              className="btn-secondary"
            >
              <Download className="w-3.5 h-3.5" />
              <span>Export Trends CSV</span>
            </button>
            <Link href="/copilot" className="btn-primary">
              <Sparkles className="w-3.5 h-3.5" />
              <span>Ask AI Copilot</span>
            </Link>
          </>
        }
      />

      <FilterBar
        filters={filters}
        onChange={setFilters}
        onReset={() => setFilters(DEFAULT_FILTERS)}
        onRefresh={() => loadData(filters)}
        loading={loading}
      />

      <ColdStartBanner error={error} onRetry={() => loadData(filters)} isRetrying={loading} />

      {/* KPI Cards Grid */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <KPICard
          label="Total Revenue"
          value={fmtCurrency(data?.kpis?.total_revenue)}
          subValue={`AOV: ${fmtCurrency(data?.kpis?.average_order_value)}`}
          trend="neutral"
          icon={DollarSign}
          loading={loading && !data}
        />
        <KPICard
          label="Total Profit"
          value={fmtCurrency(data?.kpis?.total_profit)}
          subValue={`Margin: ${fmtPct(data?.kpis?.profit_margin_pct)}`}
          trend={(data?.kpis?.profit_margin_pct ?? 0) >= 0 ? "up" : "down"}
          icon={TrendingUp}
          loading={loading && !data}
        />
        <KPICard
          label="Total Orders"
          value={data?.kpis?.total_orders?.toLocaleString() ?? "0"}
          subValue={`${data?.kpis?.total_customers?.toLocaleString() ?? "0"} Unique Customers`}
          trend="neutral"
          icon={ShoppingBag}
          loading={loading && !data}
        />
        <KPICard
          label="Units Sold"
          value={data?.kpis?.total_quantity?.toLocaleString() ?? "0"}
          subValue={`${data?.kpis?.total_products_sold?.toLocaleString() ?? "0"} Active SKUs`}
          trend="neutral"
          icon={Layers}
          loading={loading && !data}
        />
      </div>

      {/* Connected AI Intelligence Quick Strip */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <Link
          href="/forecasting"
          className="saas-card-interactive p-4 flex items-center justify-between gap-3 group"
        >
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-lg bg-blue-50 text-blue-600 flex items-center justify-center shrink-0">
              <Activity className="w-4 h-4" />
            </div>
            <div>
              <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                Sales Forecasting
              </p>
              <p className="text-xs font-semibold text-slate-800 mt-0.5">
                Recommended: <span className="text-blue-700">{data?.forecast_recommended_model || "seasonal_naive"}</span>
              </p>
            </div>
          </div>
          <ArrowRight className="w-4 h-4 text-slate-400 group-hover:text-blue-600 group-hover:translate-x-0.5 transition-all" />
        </Link>

        <Link
          href="/anomalies"
          className="saas-card-interactive p-4 flex items-center justify-between gap-3 group"
        >
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-lg bg-amber-50 text-amber-600 flex items-center justify-center shrink-0">
              <AlertTriangle className="w-4 h-4" />
            </div>
            <div>
              <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                Anomaly Monitor
              </p>
              <p className="text-xs font-semibold text-slate-800 mt-0.5">
                <span className="tabular-nums">{data?.anomaly_summary?.n_potential_anomalies ?? 110}</span> flagged candidate days
              </p>
            </div>
          </div>
          <ArrowRight className="w-4 h-4 text-slate-400 group-hover:text-amber-600 group-hover:translate-x-0.5 transition-all" />
        </Link>

        <Link
          href="/investigator"
          className="saas-card-interactive p-4 flex items-center justify-between gap-3 group"
        >
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-lg bg-indigo-50 text-indigo-600 flex items-center justify-center shrink-0">
              <Sparkles className="w-4 h-4" />
            </div>
            <div>
              <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                Root Cause Engine
              </p>
              <p className="text-xs font-semibold text-slate-800 mt-0.5">
                Run SQL Drill-Down Investigation
              </p>
            </div>
          </div>
          <ArrowRight className="w-4 h-4 text-slate-400 group-hover:text-indigo-600 group-hover:translate-x-0.5 transition-all" />
        </Link>
      </div>

      {/* Monthly Revenue & Profit Trend */}
      <div className="saas-card p-5">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 mb-4">
          <div>
            <h3 className="font-semibold text-slate-900 text-sm">Monthly Revenue & Profit Trajectory</h3>
            <p className="text-xs text-slate-500">Chronological SQLite aggregation across selected slice</p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            {data?.extremes?.highest_revenue_month && (
              <span className="text-[11px] px-2.5 py-1 bg-blue-50 text-blue-700 border border-blue-100 rounded-md font-semibold tabular-nums">
                Peak Month: {data.extremes.highest_revenue_month} ({fmtCurrency(data.extremes.highest_revenue)})
              </span>
            )}
          </div>
        </div>
        <div className="h-72 w-full">
          {data?.monthly_trends && data.monthly_trends.length > 0 ? (
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={data.monthly_trends}>
                <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                <XAxis dataKey="year_month" stroke="#94a3b8" fontSize={11} />
                <YAxis
                  stroke="#94a3b8"
                  fontSize={11}
                  tickFormatter={(val) => fmtCompactCurrency(val)}
                />
                <Tooltip
                  formatter={(value: number) => [fmtCurrency(value), ""]}
                  labelFormatter={(label) => `Period: ${label}`}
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
                  dataKey="sales"
                  stroke="#2563eb"
                  strokeWidth={2.2}
                  name="Revenue"
                  dot={false}
                  activeDot={{ r: 4 }}
                />
                <Line
                  type="monotone"
                  dataKey="profit"
                  stroke="#059669"
                  strokeWidth={1.8}
                  name="Profit"
                  dot={false}
                  activeDot={{ r: 4 }}
                />
              </LineChart>
            </ResponsiveContainer>
          ) : (
            <div className="flex items-center justify-center h-full text-slate-400 text-xs">
              {loading ? "Loading verified monthly trends..." : "No trend data for selected filter."}
            </div>
          )}
        </div>
      </div>

      {/* Category & Regional Breakdown */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="saas-card p-5">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h3 className="font-semibold text-slate-900 text-sm">Category Revenue Breakdown</h3>
              <p className="text-xs text-slate-500">Technology vs Furniture vs Office Supplies</p>
            </div>
            <Link href="/analytics" className="text-xs font-semibold text-blue-600 hover:text-blue-700">
              Deep Dive →
            </Link>
          </div>
          <div className="h-56 w-full">
            {data?.categories && data.categories.length > 0 ? (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={data.categories} layout="vertical" margin={{ left: 10 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                  <XAxis
                    type="number"
                    stroke="#94a3b8"
                    fontSize={11}
                    tickFormatter={(val) => fmtCompactCurrency(val)}
                  />
                  <YAxis type="category" dataKey="category" stroke="#64748b" fontSize={11} width={100} />
                  <Tooltip
                    formatter={(value: number) => [fmtCurrency(value), "Revenue"]}
                    contentStyle={{
                      backgroundColor: "#ffffff",
                      borderColor: "#e2e8f0",
                      borderRadius: "8px",
                      fontSize: "12px",
                    }}
                  />
                  <Bar dataKey="revenue" radius={[0, 6, 6, 0]}>
                    {data.categories.map((entry, idx) => (
                      <Cell key={idx} fill={CATEGORY_COLORS[entry.category] || "#2563eb"} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            ) : (
              <div className="flex items-center justify-center h-full text-slate-400 text-xs">
                {loading ? "Loading categories..." : "No category data."}
              </div>
            )}
          </div>
        </div>

        <div className="saas-card p-5">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h3 className="font-semibold text-slate-900 text-sm">Regional Profitability</h3>
              <p className="text-xs text-slate-500">Net profit earned across US sales territories</p>
            </div>
            <Link href="/analytics" className="text-xs font-semibold text-blue-600 hover:text-blue-700">
              View States →
            </Link>
          </div>
          <div className="h-56 w-full">
            {data?.regions && data.regions.length > 0 ? (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={data.regions}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                  <XAxis dataKey="region" stroke="#64748b" fontSize={11} />
                  <YAxis
                    stroke="#94a3b8"
                    fontSize={11}
                    tickFormatter={(val) => fmtCompactCurrency(val)}
                  />
                  <Tooltip
                    formatter={(value: number) => [fmtCurrency(value), "Profit"]}
                    contentStyle={{
                      backgroundColor: "#ffffff",
                      borderColor: "#e2e8f0",
                      borderRadius: "8px",
                      fontSize: "12px",
                    }}
                  />
                  <Bar dataKey="profit" radius={[6, 6, 0, 0]}>
                    {data.regions.map((entry, idx) => (
                      <Cell key={idx} fill={entry.profit >= 0 ? "#059669" : "#e11d48"} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            ) : (
              <div className="flex items-center justify-center h-full text-slate-400 text-xs">
                {loading ? "Loading regions..." : "No regional data."}
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Top Products & Loss-Making Products Tables */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="saas-card p-5">
          <div className="flex items-center justify-between mb-3">
            <div>
              <h3 className="font-semibold text-slate-900 text-sm">Top Products by Revenue</h3>
              <p className="text-[11px] text-slate-500">Highest revenue-generating SKUs in active slice</p>
            </div>
            <button
              type="button"
              disabled={!data?.top_products?.length}
              onClick={() =>
                data?.top_products &&
                exportToCsv("top_products.csv", data.top_products as unknown as Array<Record<string, unknown>>)
              }
              className="btn-secondary py-1 px-2.5 text-[11px]"
            >
              <Download className="w-3 h-3" />
              CSV
            </button>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 text-slate-500 border-y border-slate-200/80 uppercase text-[10px]">
                <tr>
                  <th className="p-2.5">Product Name</th>
                  <th className="p-2.5 text-right">Revenue</th>
                  <th className="p-2.5 text-right">Profit</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 tabular-nums">
                {data?.top_products?.slice(0, 6).map((p) => (
                  <tr key={p.product_id} className="hover:bg-slate-50/70">
                    <td className="p-2.5 truncate max-w-[210px] font-medium text-slate-800" title={p.product_name}>
                      {p.product_name}
                    </td>
                    <td className="p-2.5 text-right font-semibold text-slate-900">{fmtCurrency(p.revenue)}</td>
                    <td
                      className={`p-2.5 text-right font-semibold ${
                        p.profit >= 0 ? "text-emerald-600" : "text-rose-600"
                      }`}
                    >
                      {fmtCurrency(p.profit)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="saas-card p-5">
          <div className="flex items-center justify-between mb-3">
            <div>
              <h3 className="font-semibold text-slate-900 text-sm">Loss-Making Products (Margin Alert)</h3>
              <p className="text-[11px] text-slate-500">Items eroding net margin due to discounting or cost</p>
            </div>
            <button
              type="button"
              disabled={!data?.loss_making_products?.length}
              onClick={() =>
                data?.loss_making_products &&
                exportToCsv(
                  "loss_making_products.csv",
                  data.loss_making_products as unknown as Array<Record<string, unknown>>
                )
              }
              className="btn-secondary py-1 px-2.5 text-[11px]"
            >
              <Download className="w-3 h-3" />
              CSV
            </button>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 text-slate-500 border-y border-slate-200/80 uppercase text-[10px]">
                <tr>
                  <th className="p-2.5">Product Name</th>
                  <th className="p-2.5 text-right">Revenue</th>
                  <th className="p-2.5 text-right">Net Loss</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 tabular-nums">
                {data?.loss_making_products?.slice(0, 6).map((p) => (
                  <tr key={p.product_id} className="hover:bg-slate-50/70">
                    <td className="p-2.5 truncate max-w-[210px] font-medium text-slate-800" title={p.product_name}>
                      {p.product_name}
                    </td>
                    <td className="p-2.5 text-right font-medium text-slate-700">{fmtCurrency(p.revenue)}</td>
                    <td className="p-2.5 text-right text-rose-600 font-semibold">{fmtCurrency(p.profit)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
}
