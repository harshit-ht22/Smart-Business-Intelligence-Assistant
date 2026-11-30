"use client";

import { useEffect, useState } from "react";
import { Database, Play, AlertCircle, ShieldAlert } from "lucide-react";
import { api } from "@/lib/api";
import { ColdStartBanner } from "@/components/ColdStartBanner";

export default function DataExplorerPage() {
  const [table, setTable] = useState("orders");
  const [page, setPage] = useState(1);
  const [tableData, setTableData] = useState<Record<string, unknown> | null>(null);
  const [sqlInput, setSqlInput] = useState(
    "SELECT p.category, ROUND(SUM(oi.sales), 2) AS total_sales, ROUND(SUM(oi.profit), 2) AS total_profit FROM order_items oi JOIN products p ON oi.product_id = p.product_id GROUP BY p.category ORDER BY total_sales DESC LIMIT 10"
  );
  const [sqlResult, setSqlResult] = useState<Record<string, unknown> | null>(null);
  const [loadingTable, setLoadingTable] = useState(true);
  const [loadingSQL, setLoadingSQL] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [sqlError, setSqlError] = useState<string | null>(null);

  const loadTable = async () => {
    setLoadingTable(true);
    setError(null);
    try {
      const res = await api.getTables(table, page, 15);
      setTableData(res);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Failed to load table.");
    } finally {
      setLoadingTable(false);
    }
  };

  const handleRunSQL = async () => {
    setLoadingSQL(true);
    setSqlError(null);
    setSqlResult(null);
    try {
      const res = await api.runSQL(sqlInput);
      setSqlResult(res);
    } catch (err: unknown) {
      setSqlError(err instanceof Error ? err.message : "Query execution blocked or failed.");
    } finally {
      setLoadingSQL(false);
    }
  };

  useEffect(() => {
    loadTable();
  }, [table, page]);

  const rows = (tableData?.rows as Array<Record<string, unknown>>) || [];
  const counts = (tableData?.table_counts as Record<string, number>) || {};

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold text-slate-900">Relational Data & SQL Explorer</h1>
        <p className="text-sm text-slate-500 mt-0.5">
          Read-only SQLite tables with AST safety validator and customer PII protection.
        </p>
      </div>

      <ColdStartBanner error={error} onRetry={loadTable} isRetrying={loadingTable} />

      {/* Table Selector Tabs */}
      <div className="flex gap-2 border-b border-slate-200 pb-2">
        {["orders", "order_items", "products", "customers", "locations"].map((tbl) => (
          <button
            key={tbl}
            onClick={() => {
              setTable(tbl);
              setPage(1);
            }}
            className={`px-3 py-1.5 rounded-md text-xs font-medium transition-colors ${
              table === tbl
                ? "bg-blue-600 text-white"
                : "bg-white text-slate-600 hover:bg-slate-100 border border-slate-200"
            }`}
          >
            {tbl} ({counts[tbl]?.toLocaleString() || "..."})
          </button>
        ))}
      </div>

      {/* Table Preview */}
      <div className="p-5 bg-white border border-slate-200 rounded-lg shadow-sm">
        <div className="flex items-center justify-between mb-3">
          <h3 className="font-semibold text-slate-900 text-sm">Table: {table}</h3>
          <div className="flex items-center gap-2">
            <button
              onClick={() => setPage((p) => Math.max(1, p - 1))}
              disabled={page <= 1}
              className="px-2.5 py-1 text-xs border border-slate-200 rounded disabled:opacity-40"
            >
              Prev
            </button>
            <span className="text-xs text-slate-500">Page {page}</span>
            <button
              onClick={() => setPage((p) => p + 1)}
              disabled={rows.length < 15}
              className="px-2.5 py-1 text-xs border border-slate-200 rounded disabled:opacity-40"
            >
              Next
            </button>
          </div>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 text-slate-600 border-b border-slate-100">
              <tr>
                {rows[0] &&
                  Object.keys(rows[0]).map((col) => (
                    <th key={col} className="p-2 font-mono">
                      {col}
                    </th>
                  ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {rows.map((row, i) => (
                <tr key={i} className="hover:bg-slate-50/50">
                  {Object.values(row).map((val, j) => (
                    <td key={j} className="p-2 truncate max-w-[200px]">
                      {String(val ?? "")}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Safe SQL Execution Console */}
      <div className="p-5 bg-white border border-slate-200 rounded-lg shadow-sm space-y-3">
        <div className="flex items-center justify-between">
          <h3 className="font-semibold text-slate-900 text-sm">Run Read-Only SELECT Query</h3>
          <span className="text-[11px] text-slate-400">Validated by SQLSafetyValidator (SQLGlot AST)</span>
        </div>
        <textarea
          value={sqlInput}
          onChange={(e) => setSqlInput(e.target.value)}
          rows={3}
          className="w-full p-3 font-mono text-xs bg-slate-900 text-emerald-400 rounded-md focus:outline-none"
        />
        <div className="flex items-center justify-between">
          <button
            onClick={handleRunSQL}
            disabled={loadingSQL}
            className="px-4 py-2 bg-blue-600 hover:bg-blue-700 text-white rounded-md text-xs font-medium transition-colors flex items-center gap-1.5 disabled:opacity-50"
          >
            <Play className="w-3.5 h-3.5" />
            {loadingSQL ? "Validating & Running..." : "Validate & Execute SQL"}
          </button>
          <span className="text-[11px] text-slate-400">DML/DDL (DROP, DELETE, UPDATE) strictly blocked</span>
        </div>

        {Boolean(sqlError) && (
          <div className="p-3 bg-rose-50 border border-rose-200 rounded text-xs text-rose-800 flex items-start gap-2">
            <ShieldAlert className="w-4 h-4 text-rose-600 shrink-0 mt-0.5" />
            <div>
              <span className="font-semibold">Security Guard Blocked:</span> {sqlError}
            </div>
          </div>
        )}

        {sqlResult && (
          <div className="mt-4 pt-4 border-t border-slate-100">
            <div className="flex items-center justify-between text-xs text-slate-500 mb-2">
              <span>Executed in {String(sqlResult?.execution_time_ms || 0)} ms</span>
              <span>{String(sqlResult?.row_count || 0)} rows returned</span>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-50 text-slate-600 border-b border-slate-100">
                  <tr>
                    {Array.isArray(sqlResult?.columns) &&
                      sqlResult.columns.map((c: string) => (
                        <th key={c} className="p-2 font-mono">
                          {c}
                        </th>
                      ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {Array.isArray(sqlResult?.rows) &&
                    sqlResult.rows.map((r: Record<string, unknown>, i: number) => (
                      <tr key={i} className="hover:bg-slate-50/50">
                        {Object.values(r).map((v, j) => (
                          <td key={j} className="p-2 font-medium">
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
    </div>
  );
}
