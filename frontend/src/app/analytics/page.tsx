"use client";

import { useCallback, useEffect, useState } from "react";
import { Download, Users, Percent, Globe2, PackageCheck } from "lucide-react";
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
import { ColdStartBanner } from "@/components/ColdStartBanner";
import { PageHeader } from "@/components/PageHeader";
import { KPICard } from "@/components/KPICards";
import {
  AnalyticsFilterState,
  FilterBar,
  buildFilterQueryString,
} from "@/components/FilterBar";
import { api } from "@/lib/api";
import { exportToCsv, fmtCompactCurrency, fmtCurrency, fmtPct } from "@/lib/format";

type TabKey = "categories" | "regions" | "customers" | "discounts";

const DEFAULT_FILTERS: AnalyticsFilterState = {
  year: "All",
  category: "All",
  region: "All",
  segment: "All",
};

export default function AnalyticsPage() {
  const [filters, setFilters] = useState<AnalyticsFilterState>(DEFAULT_FILTERS);
  const [activeTab, setActiveTab] = useState<TabKey>("categories");
  const [data, setData] = useState<Record<string, unknown> | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadData = useCallback(async (f: AnalyticsFilterState) => {
    setLoading(true);
    setError(null);
    try {
      const qs = buildFilterQueryString(f);
      const res = await api.getAnalytics(qs);
      setData(res);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Failed to load business analytics.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadData(filters);
  }, [filters, loadData]);

  const categoriesBlock = (data?.categories as Record<string, unknown>) || {};
  const subCategories = (categoriesBlock.sub_categories as Array<Record<string, unknown>>) || [];
  const regionsBlock = (data?.regions as Record<string, unknown>) || {};
  const regions = (regionsBlock.regions as Array<Record<string, unknown>>) || [];
  const topStates = (regionsBlock.top_states_by_profit as Array<Record<string, unknown>>) || [];
  const bottomStates = (regionsBlock.bottom_states_by_profit as Array<Record<string, unknown>>) || [];
  const customersBlock = (data?.customers as Record<string, unknown>) || {};
  const segments = (customersBlock.segments as Array<Record<string, unknown>>) || [];
  const retention = (customersBlock.retention as Record<string, unknown>) || {};
  const discountTiers =
    ((data?.profitability as Record<string, unknown>)?.discount_tiers as Array<Record<string, unknown>>) || [];

  return (
    <div className="space-y-6">
      <PageHeader
        title="Business Analytics Deep Dive"
        subtitle="Multi-dimensional SQL slice analysis across sub-categories, US states, customer retention, and discount margins."
        badge="Multi-Dimensional SQL"
        badgeTone="blue"
        actions={
          <button
            type="button"
            disabled={!subCategories.length}
            onClick={() => exportToCsv("smartbi_subcategories.csv", subCategories)}
            className="btn-secondary"
          >
            <Download className="w-3.5 h-3.5" />
            <span>Export Breakdown CSV</span>
          </button>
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

      {/* Segmented Workspace Tab Switcher */}
      <div className="inline-flex flex-wrap gap-1 p-1 bg-slate-200/70 rounded-xl border border-slate-200">
        {[
          { id: "categories" as TabKey, label: "Sub-Categories & Margins", icon: PackageCheck },
          { id: "regions" as TabKey, label: "Regions & Top/Bottom States", icon: Globe2 },
          { id: "customers" as TabKey, label: "Segments & Retention", icon: Users },
          { id: "discounts" as TabKey, label: "Discount Impact", icon: Percent },
        ].map((t) => {
          const Icon = t.icon;
          const active = activeTab === t.id;
          return (
            <button
              key={t.id}
              type="button"
              onClick={() => setActiveTab(t.id)}
              className={`inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-semibold transition-all ${
                active
                  ? "bg-white text-slate-900 shadow-sm"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              <Icon className={`w-3.5 h-3.5 ${active ? "text-blue-600" : "text-slate-400"}`} />
              <span>{t.label}</span>
            </button>
          );
        })}
      </div>

      {/* Tab 1: Sub-Category Profitability */}
      {activeTab === "categories" && (
        <div className="space-y-6">
          <div className="saas-card p-5">
            <div className="flex items-center justify-between mb-4">
              <div>
                <h3 className="font-semibold text-slate-900 text-sm">Sub-Category Profit vs Loss Comparison</h3>
                <p className="text-xs text-slate-500">Green bars generate positive profit; rose bars show net losses</p>
              </div>
            </div>
            <div className="h-80 w-full">
              {subCategories.length > 0 ? (
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={subCategories} margin={{ bottom: 20 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                    <XAxis
                      dataKey="sub_category"
                      stroke="#64748b"
                      fontSize={10}
                      interval={0}
                      angle={-30}
                      textAnchor="end"
                      height={60}
                    />
                    <YAxis stroke="#94a3b8" fontSize={11} tickFormatter={(val) => fmtCompactCurrency(val)} />
                    <Tooltip
                      formatter={(val: number) => [fmtCurrency(val), "Profit"]}
                      contentStyle={{
                        backgroundColor: "#ffffff",
                        borderColor: "#e2e8f0",
                        borderRadius: "8px",
                        fontSize: "12px",
                      }}
                    />
                    <Bar dataKey="profit" radius={[4, 4, 0, 0]}>
                      {subCategories.map((entry, idx) => (
                        <Cell key={idx} fill={Number(entry.profit || 0) >= 0 ? "#059669" : "#e11d48"} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              ) : (
                <div className="flex items-center justify-center h-full text-slate-400 text-xs">
                  {loading ? "Loading sub-category metrics..." : "No sub-category data."}
                </div>
              )}
            </div>
          </div>

          <div className="saas-card p-5 overflow-x-auto">
            <h3 className="font-semibold text-slate-900 text-sm mb-3">Detailed Sub-Category Ledger</h3>
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 text-slate-500 border-y border-slate-200/80 uppercase text-[10px]">
                <tr>
                  <th className="p-2.5">Category</th>
                  <th className="p-2.5">Sub-Category</th>
                  <th className="p-2.5 text-right">Orders</th>
                  <th className="p-2.5 text-right">Revenue</th>
                  <th className="p-2.5 text-right">Profit</th>
                  <th className="p-2.5 text-right">Margin %</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 tabular-nums">
                {subCategories.map((sc, i) => (
                  <tr key={i} className="hover:bg-slate-50/70">
                    <td className="p-2.5 text-slate-500">{String(sc.category || "")}</td>
                    <td className="p-2.5 font-semibold text-slate-900">{String(sc.sub_category || "")}</td>
                    <td className="p-2.5 text-right">{Number(sc.order_count || 0).toLocaleString()}</td>
                    <td className="p-2.5 text-right font-medium">{fmtCurrency(Number(sc.revenue || 0))}</td>
                    <td
                      className={`p-2.5 text-right font-semibold ${
                        Number(sc.profit || 0) < 0 ? "text-rose-600" : "text-emerald-600"
                      }`}
                    >
                      {fmtCurrency(Number(sc.profit || 0))}
                    </td>
                    <td className="p-2.5 text-right font-medium">{fmtPct(Number(sc.profit_margin_pct || 0))}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Tab 2: Regions & Top/Bottom States */}
      {activeTab === "regions" && (
        <div className="space-y-6">
          <div className="saas-card p-5 overflow-x-auto">
            <h3 className="font-semibold text-slate-900 text-sm mb-3">Regional Territory Scorecard</h3>
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 text-slate-500 border-y border-slate-200/80 uppercase text-[10px]">
                <tr>
                  <th className="p-2.5">Region</th>
                  <th className="p-2.5 text-right">Orders</th>
                  <th className="p-2.5 text-right">Revenue</th>
                  <th className="p-2.5 text-right">Profit</th>
                  <th className="p-2.5 text-right">Margin %</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 tabular-nums">
                {regions.map((r, i) => (
                  <tr key={i} className="hover:bg-slate-50/70">
                    <td className="p-2.5 font-semibold text-slate-900">{String(r.region || "")}</td>
                    <td className="p-2.5 text-right">{Number(r.order_count || 0).toLocaleString()}</td>
                    <td className="p-2.5 text-right font-medium">{fmtCurrency(Number(r.revenue || 0))}</td>
                    <td className="p-2.5 text-right font-semibold text-emerald-600">{fmtCurrency(Number(r.profit || 0))}</td>
                    <td className="p-2.5 text-right">{fmtPct(Number(r.profit_margin_pct || 0))}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className="saas-card p-5">
              <h3 className="font-semibold text-slate-900 text-sm mb-3">Top Profitable States</h3>
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-50 text-slate-500 border-y border-slate-200/80 uppercase text-[10px]">
                  <tr>
                    <th className="p-2">State</th>
                    <th className="p-2 text-right">Revenue</th>
                    <th className="p-2 text-right">Profit</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 tabular-nums">
                  {topStates.map((s, i) => (
                    <tr key={i}>
                      <td className="p-2 font-medium text-slate-800">{String(s.state || "")}</td>
                      <td className="p-2 text-right">{fmtCurrency(Number(s.revenue || 0))}</td>
                      <td className="p-2 text-right font-semibold text-emerald-600">{fmtCurrency(Number(s.profit || 0))}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="saas-card p-5">
              <h3 className="font-semibold text-slate-900 text-sm mb-3">Lowest / Loss-Making States</h3>
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-50 text-slate-500 border-y border-slate-200/80 uppercase text-[10px]">
                  <tr>
                    <th className="p-2">State</th>
                    <th className="p-2 text-right">Revenue</th>
                    <th className="p-2 text-right">Profit</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 tabular-nums">
                  {bottomStates.map((s, i) => (
                    <tr key={i}>
                      <td className="p-2 font-medium text-slate-800">{String(s.state || "")}</td>
                      <td className="p-2 text-right">{fmtCurrency(Number(s.revenue || 0))}</td>
                      <td className="p-2 text-right font-semibold text-rose-600">{fmtCurrency(Number(s.profit || 0))}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {/* Tab 3: Customer Segments & Retention */}
      {activeTab === "customers" && (
        <div className="space-y-6">
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            <KPICard
              label="Unique Customers"
              value={Number(retention.unique_customers || 0).toLocaleString()}
              subValue="Distinct customer IDs (redacted)"
            />
            <KPICard
              label="Repeat Rate"
              value={fmtPct(Number(retention.repeat_customer_pct || 0))}
              subValue={`${Number(retention.repeat_customers || 0)} repeat buyers`}
              trend="up"
            />
            <KPICard
              label="Avg Revenue / Customer"
              value={fmtCurrency(Number(retention.avg_revenue_per_customer || 0))}
            />
            <KPICard
              label="Avg Orders / Customer"
              value={Number(retention.avg_orders_per_customer || 0).toFixed(2)}
            />
          </div>

          <div className="saas-card p-5 overflow-x-auto">
            <h3 className="font-semibold text-slate-900 text-sm mb-3">Customer Segment Contribution</h3>
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 text-slate-500 border-y border-slate-200/80 uppercase text-[10px]">
                <tr>
                  <th className="p-2.5">Segment</th>
                  <th className="p-2.5 text-right">Orders</th>
                  <th className="p-2.5 text-right">Revenue</th>
                  <th className="p-2.5 text-right">Profit</th>
                  <th className="p-2.5 text-right">Margin %</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 tabular-nums">
                {segments.map((seg, i) => (
                  <tr key={i} className="hover:bg-slate-50/70">
                    <td className="p-2.5 font-semibold text-slate-900">{String(seg.segment || "")}</td>
                    <td className="p-2.5 text-right">{Number(seg.order_count || 0).toLocaleString()}</td>
                    <td className="p-2.5 text-right font-medium">{fmtCurrency(Number(seg.revenue || 0))}</td>
                    <td className="p-2.5 text-right font-semibold text-emerald-600">{fmtCurrency(Number(seg.profit || 0))}</td>
                    <td className="p-2.5 text-right">{fmtPct(Number(seg.profit_margin_pct || 0))}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Tab 4: Discount Tiers */}
      {activeTab === "discounts" && (
        <div className="saas-card p-5">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h3 className="font-semibold text-slate-900 text-sm">Discount Tier Profitability Matrix</h3>
              <p className="text-xs text-slate-500">
                Empirical SQLite evidence proving discounts above 20% systematically erode profit margins
              </p>
            </div>
            <button
              type="button"
              disabled={!discountTiers.length}
              onClick={() => exportToCsv("discount_tiers.csv", discountTiers)}
              className="btn-secondary"
            >
              <Download className="w-3.5 h-3.5" />
              Export CSV
            </button>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 text-slate-500 border-y border-slate-200/80 uppercase text-[10px]">
                <tr>
                  <th className="p-2.5">Discount Tier</th>
                  <th className="p-2.5 text-right">Orders</th>
                  <th className="p-2.5 text-right">Revenue</th>
                  <th className="p-2.5 text-right">Profit / Loss</th>
                  <th className="p-2.5 text-right">Margin %</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 tabular-nums">
                {discountTiers.map((dt, idx) => (
                  <tr key={idx} className="hover:bg-slate-50/70">
                    <td className="p-2.5 font-semibold text-slate-900">{String(dt.discount_tier || dt.tier || "")}</td>
                    <td className="p-2.5 text-right">{Number(dt.order_count || dt.orders || 0).toLocaleString()}</td>
                    <td className="p-2.5 text-right font-medium">{fmtCurrency(Number(dt.revenue || dt.sales || 0))}</td>
                    <td
                      className={`p-2.5 text-right font-semibold ${
                        Number(dt.profit || 0) < 0 ? "text-rose-600" : "text-emerald-600"
                      }`}
                    >
                      {fmtCurrency(Number(dt.profit || 0))}
                    </td>
                    <td
                      className={`p-2.5 text-right font-semibold ${
                        Number(dt.profit_margin_pct || 0) < 0 ? "text-rose-600" : "text-slate-700"
                      }`}
                    >
                      {fmtPct(Number(dt.profit_margin_pct || 0))}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
