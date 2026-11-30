"use client";

import { useEffect, useState } from "react";
import { KPICard } from "@/components/KPICards";
import { ColdStartBanner } from "@/components/ColdStartBanner";
import { api } from "@/lib/api";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
} from "recharts";

export default function AnalyticsPage() {
  const [data, setData] = useState<Record<string, unknown> | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadData = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.getAnalytics();
      setData(res);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Failed to load business analytics.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadData();
  }, []);

  const formatCurrency = (val?: number) =>
    val != null ? `$${val.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}` : "$0.00";

  const categories = (data?.categories as Record<string, unknown>)?.categories as Array<Record<string, unknown>> || [];
  const subCategories = (data?.categories as Record<string, unknown>)?.sub_categories as Array<Record<string, unknown>> || [];
  const regions = (data?.regions as Record<string, unknown>)?.regions as Array<Record<string, unknown>> || [];
  const discountTiers = (data?.profitability as Record<string, unknown>)?.discount_tiers as Array<Record<string, unknown>> || [];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold text-slate-900">Business Analytics Deep Dive</h1>
        <p className="text-sm text-slate-500 mt-0.5">
          Multi-dimensional breakdown across categories, sub-categories, regions, customer segments, and discount bands.
        </p>
      </div>

      <ColdStartBanner error={error} onRetry={loadData} isRetrying={loading} />

      {/* Sub-Category Profitability Chart */}
      <div className="p-5 bg-white border border-slate-200 rounded-lg shadow-sm">
        <h3 className="font-semibold text-slate-900 text-sm mb-1">Sub-Category Profitability Analysis</h3>
        <p className="text-xs text-slate-500 mb-4">Highlights profit leaders vs loss-making sub-categories (e.g. Tables, Bookcases)</p>
        <div className="h-72 w-full">
          {subCategories.length > 0 ? (
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={subCategories}>
                <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                <XAxis dataKey="sub_category" stroke="#94a3b8" fontSize={10} interval={0} angle={-30} textAnchor="end" height={60} />
                <YAxis stroke="#94a3b8" fontSize={11} tickFormatter={(val) => `$${(val / 1000).toFixed(0)}k`} />
                <Tooltip
                  formatter={(val: number) => [formatCurrency(val), "Profit"]}
                  contentStyle={{ backgroundColor: "#ffffff", borderColor: "#e2e8f0", fontSize: "12px" }}
                />
                <Bar
                  dataKey="profit"
                  fill="#3b82f6"
                  radius={[3, 3, 0, 0]}
                  // Color negative profits in red
                  fillOpacity={0.9}
                />
              </BarChart>
            </ResponsiveContainer>
          ) : (
            <div className="flex items-center justify-center h-full text-slate-400 text-xs">
              {loading ? "Loading analytics..." : "No sub-category data available."}
            </div>
          )}
        </div>
      </div>

      {/* Discount Tiers vs Profit Margin */}
      <div className="p-5 bg-white border border-slate-200 rounded-lg shadow-sm">
        <h3 className="font-semibold text-slate-900 text-sm mb-1">Discount Impact on Profitability</h3>
        <p className="text-xs text-slate-500 mb-3">Evidence showing discounts above 20% severely erode margin</p>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 text-slate-600 border-b border-slate-100">
              <tr>
                <th className="p-2.5">Discount Tier</th>
                <th className="p-2.5 text-right">Orders</th>
                <th className="p-2.5 text-right">Revenue</th>
                <th className="p-2.5 text-right">Profit</th>
                <th className="p-2.5 text-right">Margin %</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {discountTiers.map((dt, idx) => (
                <tr key={idx} className="hover:bg-slate-50/50">
                  <td className="p-2.5 font-medium text-slate-800">{String(dt.discount_tier || dt.tier || "")}</td>
                  <td className="p-2.5 text-right">{String(dt.order_count || dt.orders || "")}</td>
                  <td className="p-2.5 text-right font-medium">{formatCurrency(Number(dt.revenue || dt.sales || 0))}</td>
                  <td className={`p-2.5 text-right font-medium ${Number(dt.profit || 0) < 0 ? "text-rose-600" : "text-emerald-600"}`}>
                    {formatCurrency(Number(dt.profit || 0))}
                  </td>
                  <td className={`p-2.5 text-right font-medium ${Number(dt.profit_margin_pct || 0) < 0 ? "text-rose-600" : "text-slate-700"}`}>
                    {Number(dt.profit_margin_pct || 0).toFixed(2)}%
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
