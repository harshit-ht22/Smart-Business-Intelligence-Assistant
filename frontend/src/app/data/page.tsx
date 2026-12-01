"use client";

import { useCallback, useEffect, useState } from "react";
import { Play, ShieldAlert, ShieldCheck, Download, Database, Sparkles } from "lucide-react";
import { api } from "@/lib/api";
import { exportToCsv } from "@/lib/format";
import { ColdStartBanner } from "@/components/ColdStartBanner";
import { PageHeader } from "@/components/PageHeader";

const SQL_PRESETS = [
  {
    label: "Category Revenue & Profit",
    sql: "SELECT p.category, COUNT(DISTINCT oi.order_id) AS orders, ROUND(SUM(oi.sales), 2) AS total_sales, ROUND(SUM(oi.profit), 2) AS total_profit FROM order_items oi JOIN products p ON oi.product_id = p.product_id GROUP BY p.category ORDER BY total_sales DESC LIMIT 10",
  },
  {
    label: "Loss-Making Sub-Categories",
    sql: "SELECT p.category, p.sub_category, ROUND(SUM(oi.sales), 2) AS sales, ROUND(SUM(oi.profit), 2) AS profit FROM order_items oi JOIN products p ON oi.product_id = p.product_id GROUP BY p.category, p.sub_category HAVING SUM(oi.profit) < 0 ORDER BY profit ASC LIMIT 10",
  },
  {
    label: "Top Regions by Profit",
    sql: "SELECT l.region, COUNT(DISTINCT o.order_id) AS orders, ROUND(SUM(oi.sales), 2) AS sales, ROUND(SUM(oi.profit), 2) AS profit FROM order_items oi JOIN orders o ON oi.order_id = o.order_id JOIN locations l ON o.location_id = l.location_id GROUP BY l.region ORDER BY profit DESC LIMIT 10",
  },
  {
    label: "Test Guard: Block DROP",
    sql: "DROP TABLE products;",
  },
];

export default function DataExplorerPage() {
  const [table, setTable] = useState("orders");
  const [page, setPage] = useState(1);
  const [tableData, setTableData] = useState<Record<string, unknown> | null>(null);
  const [sqlInput, setSqlInput] = useState(SQL_PRESETS[0].sql);
  const [sqlResult, setSqlResult] = useState<Record<string, unknown> | null>(null);
  const [loadingTable, setLoadingTable] = useState(true);
  const [loadingSQL, setLoadingSQL] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [sqlError, setSqlError] = useState<string | null>(null);

  const loadTable = useCallback(async () => {
    setLoadingTable(true);
    setError(null);
    try {
      const res = await api.getTables(table, page, 12);
      setTableData(res);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Failed to load table.");
    } finally {
      setLoadingTable(false);
    }
  }, [table, page]);

  const handleRunSQL = async (customSql?: string) => {
    const queryText = (customSql ?? sqlInput).trim();
    if (!queryText) return;
    setLoadingSQL(true);
    setSqlError(null);
    setSqlResult(null);
    try {
      const res = await api.runSQL(queryText);
      setSqlResult(res);
    } catch (err: unknown) {
      setSqlError(err instanceof Error ? err.message : "Query blocked or failed.");
    } finally {
      setLoadingSQL(false);
    }
  };

  useEffect(() => {
    loadTable();
  }, [loadTable]);

  const rows = (tableData?.rows as Array<Record<string, unknown>>) || [];
  const counts = (tableData?.table_counts as Record<string, number>) || {};

  return (
    <div className="space-y-6">
      <PageHeader
        title="Relational Data & SQL Explorer"
        subtitle="Read-only SQLite warehouse browser with SQLGlot AST safety validation and automatic public PII redaction."
        badge="PRAGMA query_only = ON"
        badgeTone="emerald"
        actions={
          <button
            type="button"
            disabled={!rows.length}
            onClick={() => exportToCsv(`superstore_${table}_p${page}.csv`, rows)}
            className="btn-secondary"
          >
            <Download className="w-3.5 h-3.5" />
            <span>Export Page CSV</span>
          </button>
        }
      />

      <ColdStartBanner error={error} onRetry={loadTable} isRetrying={loadingTable} />

      {/* Read-Only SQL Console */}
      <div className="saas-card p-5 space-y-3.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Database className="w-4 h-4 text-blue-600" />
            <h3 className="font-semibold text-slate-900 text-sm">Interactive Read-Only SQL Console</h3>
          </div>
          <span className="inline-flex items-center gap-1 text-[11px] font-medium text-emerald-700 bg-emerald-50 border border-emerald-200 px-2.5 py-0.5 rounded-full">
            <ShieldCheck className="w-3.5 h-3.5" />
            SQLSafetyValidator Active
          </span>
        </div>

        {/* One-Click Presets */}
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="text-[11px] font-semibold text-slate-400 inline-flex items-center gap-1 mr-1">
            <Sparkles className="w-3 h-3 text-blue-600" />
            Quick Queries:
          </span>
          {SQL_PRESETS.map((preset, idx) => (
            <button
              key={idx}
              type="button"
              onClick={() => {
                setSqlInput(preset.sql);
                handleRunSQL(preset.sql);
              }}
              className={`px-2.5 py-1 rounded-md text-[11px] font-semibold border transition-colors ${
                preset.label.includes("Block")
                  ? "bg-rose-50 text-rose-700 border-rose-200 hover:bg-rose-100"
                  : "bg-slate-50 text-slate-700 border-slate-200 hover:bg-blue-50 hover:text-blue-700 hover:border-blue-200"
              }`}
            >
              {preset.label}
            </button>
          ))}
        </div>

        <textarea
          value={sqlInput}
          onChange={(e) => setSqlInput(e.target.value)}
          rows={3}
          className="w-full p-3.5 font-mono text-xs bg-slate-900 text-emerald-300 rounded-xl border border-slate-800 focus:outline-none focus:ring-2 focus:ring-blue-500/40"
        />

        <div className="flex flex-wrap items-center justify-between gap-2">
          <button
            type="button"
            onClick={() => handleRunSQL()}
            disabled={loadingSQL}
            className="btn-primary"
          >
            <Play className="w-3.5 h-3.5" />
            <span>{loadingSQL ? "Validating & Running..." : "Validate & Execute SQL"}</span>
          </button>
          <span className="text-[11px] text-slate-400">
            Single SELECT / WITH...SELECT only · DML/DDL (`DROP`, `DELETE`, `UPDATE`, `PRAGMA`) rejected
          </span>
        </div>

        {sqlError && (
          <div className="p-3.5 bg-rose-50 border border-rose-200 rounded-xl text-xs text-rose-800 flex items-start gap-2.5">
            <ShieldAlert className="w-4 h-4 text-rose-600 shrink-0 mt-0.5" />
            <div>
              <span className="font-bold">Security Guard Blocked:</span> {sqlError}
            </div>
          </div>
        )}

        {sqlResult && (
          <div className="mt-3 pt-3 border-t border-slate-200/80 space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-500 tabular-nums">
              <span>
                Executed in <strong className="text-slate-800">{String(sqlResult?.execution_time_ms || 0)} ms</strong> ·{" "}
                <strong className="text-slate-800">{String(sqlResult?.row_count || 0)} rows</strong> returned (cap{" "}
                {String(sqlResult?.applied_limit || 1000)})
              </span>
              {Array.isArray(sqlResult?.rows) && sqlResult.rows.length > 0 && (
                <button
                  type="button"
                  onClick={() =>
                    exportToCsv("sql_query_result.csv", sqlResult.rows as Array<Record<string, unknown>>)
                  }
                  className="btn-secondary py-1 px-2 text-[11px]"
                >
                  <Download className="w-3 h-3" />
                  Export Result CSV
                </button>
              )}
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-50 text-slate-600 border-y border-slate-200/80">
                  <tr>
                    {Array.isArray(sqlResult?.columns) &&
                      sqlResult.columns.map((c: string) => (
                        <th key={c} className="p-2 font-mono text-[11px]">
                          {c}
                        </th>
                      ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 tabular-nums">
                  {Array.isArray(sqlResult?.rows) &&
                    sqlResult.rows.map((r: Record<string, unknown>, i: number) => (
                      <tr key={i} className="hover:bg-slate-50/70">
                        {Object.values(r).map((v, j) => (
                          <td key={j} className="p-2 font-medium text-slate-800">
                            {String(v ?? "")}
                          </td>
                        ))}
                      </tr>
                    ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>

      {/* Table Selector & Preview */}
      <div className="saas-card p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="inline-flex flex-wrap gap-1.5">
            {["orders", "order_items", "products", "customers", "locations"].map((tbl) => (
              <button
                key={tbl}
                type="button"
                onClick={() => {
                  setTable(tbl);
                  setPage(1);
                }}
                className={`px-3 py-1.5 rounded-lg text-xs font-semibold transition-all border ${
                  table === tbl
                    ? "bg-slate-900 text-white border-slate-900 shadow-sm"
                    : "bg-white text-slate-600 border-slate-200 hover:bg-slate-50"
                }`}
              >
                {tbl} <span className="opacity-70 font-normal tabular-nums">({counts[tbl]?.toLocaleString() || "..."})</span>
              </button>
            ))}
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setPage((p) => Math.max(1, p - 1))}
              disabled={page <= 1}
              className="btn-secondary py-1 px-2.5"
            >
              Prev
            </button>
            <span className="text-xs font-medium text-slate-500 tabular-nums">Page {page}</span>
            <button
              type="button"
              onClick={() => setPage((p) => p + 1)}
              disabled={rows.length < 12}
              className="btn-secondary py-1 px-2.5"
            >
              Next
            </button>
          </div>
        </div>

        {(table === "customers" || table === "locations") && (
          <div className="text-[11px] bg-blue-50/80 border border-blue-200 text-blue-800 px-3 py-1.5 rounded-lg">
            <strong>Public PII Redaction Active:</strong> `customer_name`, `customer_id`, and `postal_code` are excluded from public table previews.
          </div>
        )}

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 text-slate-600 border-y border-slate-200/80">
              <tr>
                {rows[0] &&
                  Object.keys(rows[0]).map((col) => (
                    <th key={col} className="p-2.5 font-mono text-[11px]">
                      {col}
                    </th>
                  ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 tabular-nums">
              {rows.map((row, i) => (
                <tr key={i} className="hover:bg-slate-50/70">
                  {Object.values(row).map((val, j) => (
                    <td key={j} className="p-2.5 truncate max-w-[220px] text-slate-800">
                      {String(val ?? "")}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
