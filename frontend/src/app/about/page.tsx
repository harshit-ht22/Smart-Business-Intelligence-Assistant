"use client";

import { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import { GraduationCap, Database, ShieldCheck, Cpu, ArrowRight, KeyRound } from "lucide-react";
import { api } from "@/lib/api";
import { AboutMetadata } from "@/lib/types";
import { ColdStartBanner } from "@/components/ColdStartBanner";
import { PageHeader } from "@/components/PageHeader";

const SCHEMA_TABLES = [
  {
    name: "order_items",
    rows: "9,994 rows",
    role: "Fact Table",
    columns: ["row_id (PK)", "order_id (FK)", "product_id (FK)", "sales", "quantity", "discount", "profit"],
  },
  {
    name: "orders",
    rows: "5,009 rows",
    role: "Header Table",
    columns: ["order_id (PK)", "order_date", "ship_date", "ship_mode", "customer_id (FK)", "location_id (FK)"],
  },
  {
    name: "products",
    rows: "1,862 rows",
    role: "Dimension",
    columns: ["product_id (PK)", "category", "sub_category", "product_name"],
  },
  {
    name: "customers",
    rows: "793 rows",
    role: "Dimension (PII Redacted)",
    columns: ["customer_id (PK)", "customer_name [masked]", "segment"],
  },
  {
    name: "locations",
    rows: "632 rows",
    role: "Geography",
    columns: ["location_id (PK)", "country", "region", "state", "city", "postal_code [masked]"],
  },
];

export default function AboutPage() {
  const [data, setData] = useState<AboutMetadata | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadData = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.getAbout();
      setData(res);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Failed to load project metadata.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadData();
  }, [loadData]);

  return (
    <div className="space-y-6 max-w-5xl">
      <PageHeader
        title="University Project Submission"
        subtitle="Academic Architecture Documentation — Database for Data Science · Relational SQLite + Deep Learning + Grounded LLM/RAG."
        badge="3NF Relational Warehouse"
        badgeTone="blue"
        actions={
          <Link href="/data" className="btn-primary">
            <Database className="w-3.5 h-3.5" />
            <span>Open SQL Explorer</span>
          </Link>
        }
      />

      <ColdStartBanner error={error} onRetry={loadData} isRetrying={loading} />

      {/* Academic Mission Card */}
      <div className="saas-card p-5 space-y-2">
        <div className="flex items-center gap-2 text-blue-700 font-semibold text-sm">
          <GraduationCap className="w-5 h-5" />
          <span>Core Academic Differentiator</span>
        </div>
        <p className="text-xs sm:text-sm text-slate-700 leading-relaxed">
          SmartBI unifies <strong>Normalized Relational Database Analytics</strong>, <strong>Deep Learning</strong> (LSTM Sales Forecasting &amp; 1D-CNN Anomaly Detection), <strong>ChromaDB RAG</strong>, and <strong>Gemini Text-to-SQL</strong> into a single connected system. Unlike unconstrained chatbots, every numerical claim is verified against live SQLite evidence before presentation.
        </p>
      </div>

      {/* 5 Normalized Tables Visual ER Cards */}
      <div className="saas-card p-5 space-y-4">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2 text-slate-900 font-semibold text-sm">
            <Database className="w-4 h-4 text-blue-600" />
            <span>5-Table Normalized Relational Schema (SQLite)</span>
          </div>
          <span className="text-[11px] font-semibold px-2.5 py-0.5 bg-slate-100 text-slate-700 rounded-full">
            $2,297,200.86 Sales · $286,397.02 Profit
          </span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
          {SCHEMA_TABLES.map((tbl) => (
            <div key={tbl.name} className="p-3.5 rounded-xl bg-slate-50 border border-slate-200/90 space-y-2">
              <div className="flex items-center justify-between">
                <span className="font-mono font-bold text-xs text-slate-900">{tbl.name}</span>
                <span className="text-[10px] font-semibold px-2 py-0.5 rounded bg-white border border-slate-200 text-slate-600">
                  {tbl.rows}
                </span>
              </div>
              <div className="text-[10px] uppercase tracking-wider font-semibold text-blue-700">{tbl.role}</div>
              <ul className="space-y-1 text-[11px] font-mono text-slate-600 pt-1 border-t border-slate-200/70">
                {tbl.columns.map((c) => (
                  <li key={c} className="flex items-center gap-1.5">
                    <KeyRound className={`w-3 h-3 shrink-0 ${c.includes("(PK)") ? "text-amber-600" : c.includes("(FK)") ? "text-blue-600" : "text-slate-300"}`} />
                    <span>{c}</span>
                  </li>
                ))}
              </ul>
            </div>
          ))}
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs pt-2">
          {data?.normalization?.map((norm, i) => (
            <div key={i} className="p-3.5 bg-blue-50/50 border border-blue-100 rounded-xl">
              <span className="font-bold text-blue-900">{norm.form}</span>
              <p className="text-slate-700 mt-1 leading-relaxed">{norm.detail}</p>
            </div>
          ))}
        </div>
      </div>

      {/* Security & AI Pipeline 2-Column Split */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="saas-card p-5 space-y-3">
          <div className="flex items-center gap-2 text-slate-900 font-semibold text-sm">
            <ShieldCheck className="w-4 h-4 text-emerald-600" />
            <span>Database Security (Defense-in-Depth)</span>
          </div>
          <ul className="space-y-2 text-xs text-slate-700">
            {data?.security_layers?.map((sec, i) => (
              <li key={i} className="flex items-start gap-2">
                <span className="w-1.5 h-1.5 rounded-full bg-emerald-500 mt-1.5 shrink-0" />
                <span>{sec}</span>
              </li>
            ))}
          </ul>
        </div>

        <div className="saas-card p-5 space-y-3">
          <div className="flex items-center gap-2 text-slate-900 font-semibold text-sm">
            <Cpu className="w-4 h-4 text-indigo-600" />
            <span>Connected End-to-End AI Pipeline</span>
          </div>
          <ol className="space-y-2 text-xs text-slate-700">
            {data?.ai_pipeline?.map((step, i) => (
              <li key={i} className="flex items-start gap-2">
                <span className="w-5 h-5 rounded-full bg-indigo-50 text-indigo-700 font-bold text-[10px] flex items-center justify-center shrink-0">
                  {i + 1}
                </span>
                <span className="pt-0.5">{step}</span>
              </li>
            ))}
          </ol>
          <div className="pt-2">
            <Link href="/copilot" className="inline-flex items-center gap-1 text-xs font-semibold text-blue-600 hover:text-blue-800">
              <span>Try the Connected Copilot Live</span>
              <ArrowRight className="w-3.5 h-3.5" />
            </Link>
          </div>
        </div>
      </div>
    </div>
  );
}
