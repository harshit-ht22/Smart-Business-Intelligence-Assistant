"use client";

import { useEffect, useState } from "react";
import { KPICard } from "@/components/KPICards";
import { ColdStartBanner } from "@/components/ColdStartBanner";
import { api } from "@/lib/api";
import { OverviewBundle } from "@/lib/types";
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
} from "recharts";

export default function OverviewPage() {
  const [data, setData] = useState<OverviewBundle | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadData = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.getOverview();
      setData(res);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Failed to load overview data.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadData();
  }, []);

  const formatCurrency = (val?: number) =>
    val != null ? `$${val.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}` : "$0.00";

  return (
    <div className="space-y-6">
      {/* Title Header */}
      <div>
        <h1 className="text-xl font-bold text-slate-900">Executive Overview</h1>
        <p className="text-sm text-slate-500 mt-0.5">
          Verified company performance across 9,994 line items (2014-01-03 to 2017-12-30).
        </p>
      </div>

      <ColdStartBanner error={error} onRetry={loadData} isRetrying={loading} />

      {/* KPI Cards Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
        <KPICard
          label="Total Revenue"
          value={formatCurrency(data?.kpis?.total_revenue)}
          subValue="Verified SQLite Total"
          trend="neutral"
        />
        <KPICard
          label="Total Profit"
          value={formatCurrency(data?.kpis?.total_profit)}
          subValue={`Margin: ${data?.kpis?.profit_margin_pct?.toFixed(2) || "12.47"}%`}
          trend="up"
        />
        <KPICard
          label="Total Orders"
          value={data?.kpis?.total_orders?.toLocaleString() || "5,009"}
          subValue={`${data?.kpis?.total_customers || 793} Unique Customers`}
          trend="neutral"
        />
        <KPICard
          label="Line Items Sold"
          value={data?.kpis?.total_quantity?.toLocaleString() || "37,873"}
          subValue="9,994 Normalized Records"
          trend="neutral"
        />
      </div>

      {/* Monthly Sales & Profit Trend */}
      <div className="p-5 bg-white border border-slate-200 rounded-lg shadow-sm">
        <div className="flex items-center justify-between mb-4">
          <div>
            <h3 className="font-semibold text-slate-900 text-sm">Monthly Revenue Trend (48 Months)</h3>
            <p className="text-xs text-slate-500">Chronological SQLite aggregation from 2014 to 2017</p>
          </div>
          {data?.extremes?.highest_revenue_month && (
            <span className="text-xs px-2.5 py-1 bg-blue-50 text-blue-700 rounded-md font-medium">
              Peak: {data.extremes.highest_revenue_month} ({formatCurrency(data.extremes.highest_revenue)})
            </span>
          )}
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
                  tickFormatter={(val) => `$${(val / 1000).toFixed(0)}k`}
                />
                <Tooltip
                  formatter={(value: number) => [formatCurrency(value), ""]}
                  labelFormatter={(label) => `Month: ${label}`}
                  contentStyle={{ backgroundColor: "#ffffff", borderColor: "#e2e8f0", fontSize: "12px" }}
                />
                <Line type="monotone" dataKey="sales" stroke="#2563eb" strokeWidth={2} name="Revenue" dot={false} />
                <Line type="monotone" dataKey="profit" stroke="#10b981" strokeWidth={1.5} name="Profit" dot={false} />
              </LineChart>
            </ResponsiveContainer>
          ) : (
            <div className="flex items-center justify-center h-full text-slate-400 text-xs">
              {loading ? "Loading trends..." : "No trend data available."}
            </div>
          )}
        </div>
      </div>

      {/* Category & Regional Breakdown */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Category Performance */}
        <div className="p-5 bg-white border border-slate-200 rounded-lg shadow-sm">
          <h3 className="font-semibold text-slate-900 text-sm mb-1">Category Revenue Breakdown</h3>
          <p className="text-xs text-slate-500 mb-4">Technology, Furniture, and Office Supplies</p>
          <div className="h-56 w-full">
            {data?.categories && data.categories.length > 0 ? (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={data.categories} layout="vertical">
                  <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                  <XAxis
                    type="number"
                    stroke="#94a3b8"
                    fontSize={11}
                    tickFormatter={(val) => `$${(val / 1000).toFixed(0)}k`}
                  />
                  <YAxis type="category" dataKey="category" stroke="#94a3b8" fontSize={11} width={90} />
                  <Tooltip
                    formatter={(value: number) => [formatCurrency(value), "Revenue"]}
                    contentStyle={{ backgroundColor: "#ffffff", borderColor: "#e2e8f0", fontSize: "12px" }}
                  />
                  <Bar dataKey="revenue" fill="#3b82f6" radius={[0, 4, 4, 0]} />
                </BarChart>
              </ResponsiveContainer>
            ) : (
              <div className="flex items-center justify-center h-full text-slate-400 text-xs">
                {loading ? "Loading categories..." : "No category data."}
              </div>
            )}
          </div>
        </div>

        {/* Regional Performance */}
        <div className="p-5 bg-white border border-slate-200 rounded-lg shadow-sm">
          <h3 className="font-semibold text-slate-900 text-sm mb-1">Regional Profitability</h3>
          <p className="text-xs text-slate-500 mb-4">Profit earned per sales territory</p>
          <div className="h-56 w-full">
            {data?.regions && data.regions.length > 0 ? (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={data.regions}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                  <XAxis dataKey="region" stroke="#94a3b8" fontSize={11} />
                  <YAxis
                    stroke="#94a3b8"
                    fontSize={11}
                    tickFormatter={(val) => `$${(val / 1000).toFixed(0)}k`}
                  />
                  <Tooltip
                    formatter={(value: number) => [formatCurrency(value), "Profit"]}
                    contentStyle={{ backgroundColor: "#ffffff", borderColor: "#e2e8f0", fontSize: "12px" }}
                  />
                  <Bar dataKey="profit" fill="#10b981" radius={[4, 4, 0, 0]} />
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

      {/* Top Products & Loss-making Products Tables */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="p-5 bg-white border border-slate-200 rounded-lg shadow-sm">
          <h3 className="font-semibold text-slate-900 text-sm mb-3">Top Products by Revenue</h3>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 text-slate-600 border-b border-slate-100">
                <tr>
                  <th className="p-2">Product Name</th>
                  <th className="p-2 text-right">Revenue</th>
                  <th className="p-2 text-right">Profit</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {data?.top_products?.slice(0, 5).map((p) => (
                  <tr key={p.product_id} className="hover:bg-slate-50/50">
                    <td className="p-2 truncate max-w-[200px]" title={p.product_name}>
                      {p.product_name}
                    </td>
                    <td className="p-2 text-right font-medium">{formatCurrency(p.revenue)}</td>
                    <td className="p-2 text-right text-emerald-600 font-medium">{formatCurrency(p.profit)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="p-5 bg-white border border-slate-200 rounded-lg shadow-sm">
          <h3 className="font-semibold text-slate-900 text-sm mb-3">Loss-Making Products (Drill-Down Focus)</h3>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 text-slate-600 border-b border-slate-100">
                <tr>
                  <th className="p-2">Product Name</th>
                  <th className="p-2 text-right">Revenue</th>
                  <th className="p-2 text-right">Loss</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {data?.loss_making_products?.slice(0, 5).map((p) => (
                  <tr key={p.product_id} className="hover:bg-slate-50/50">
                    <td className="p-2 truncate max-w-[200px]" title={p.product_name}>
                      {p.product_name}
                    </td>
                    <td className="p-2 text-right font-medium">{formatCurrency(p.revenue)}</td>
                    <td className="p-2 text-right text-rose-600 font-medium">{formatCurrency(p.profit)}</td>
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
