"use client";

import { useEffect, useState } from "react";
import { GraduationCap, Database, ShieldCheck, Cpu, Layers } from "lucide-react";
import { api } from "@/lib/api";
import { AboutMetadata } from "@/lib/types";
import { ColdStartBanner } from "@/components/ColdStartBanner";

export default function AboutPage() {
  const [data, setData] = useState<AboutMetadata | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadData = async () => {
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
  };

  useEffect(() => {
    loadData();
  }, []);

  return (
    <div className="space-y-6 max-w-4xl">
      <div>
        <h1 className="text-xl font-bold text-slate-900">University Project Submission</h1>
        <p className="text-sm text-slate-500 mt-0.5">
          Academic documentation for <strong>Database for Data Science</strong>: Architecture, Relational Schema, Normalization, SQL Safety, and AI Integration.
        </p>
      </div>

      <ColdStartBanner error={error} onRetry={loadData} isRetrying={loading} />

      {/* Academic Highlights */}
      <div className="p-5 bg-white border border-slate-200 rounded-lg shadow-sm space-y-3">
        <div className="flex items-center gap-2 text-blue-700 font-semibold text-sm">
          <GraduationCap className="w-5 h-5" />
          Project Overview & Academic Core
        </div>
        <p className="text-xs text-slate-700 leading-relaxed">
          SmartBI is an end-to-end intelligent Business Intelligence assistant designed to bridge relational database analytics, deep learning (LSTM forecasting & 1D-CNN anomaly detection), semantic retrieval (ChromaDB RAG), and Large Language Model reasoning (Gemini Text-to-SQL) into <strong>one unified, evidence-grounded system</strong>.
        </p>
      </div>

      {/* Database Schema & Normalization */}
      <div className="p-5 bg-white border border-slate-200 rounded-lg shadow-sm space-y-4">
        <div className="flex items-center gap-2 text-slate-900 font-semibold text-sm">
          <Database className="w-4 h-4 text-blue-600" />
          Relational Database Design & Normalization (SQLite)
        </div>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs">
          {data?.normalization?.map((norm, i) => (
            <div key={i} className="p-3 bg-slate-50 border border-slate-200 rounded">
              <span className="font-bold text-slate-800">{norm.form}</span>
              <p className="text-slate-600 mt-1">{norm.detail}</p>
            </div>
          ))}
        </div>
        <div className="text-xs text-slate-600 leading-relaxed">
          <strong>5 Normalized Tables:</strong>
          <ul className="list-disc list-inside mt-1 space-y-0.5">
            <li><strong>customers:</strong> `customer_id` (PK), `customer_name`, `segment` (793 rows)</li>
            <li><strong>locations:</strong> `location_id` (PK), `country`, `region`, `state`, `city`, `postal_code` (632 rows)</li>
            <li><strong>products:</strong> `product_id` (PK), `category`, `sub_category`, `product_name` (1,862 rows)</li>
            <li><strong>orders:</strong> `order_id` (PK), `order_date`, `ship_date`, `ship_mode`, `customer_id` (FK), `location_id` (FK) (5,009 rows)</li>
            <li><strong>order_items:</strong> `row_id` (PK), `order_id` (FK), `product_id` (FK), `sales`, `quantity`, `discount`, `profit` (9,994 rows)</li>
          </ul>
        </div>
      </div>

      {/* SQL Safety & Defense-in-Depth */}
      <div className="p-5 bg-white border border-slate-200 rounded-lg shadow-sm space-y-3">
        <div className="flex items-center gap-2 text-slate-900 font-semibold text-sm">
          <ShieldCheck className="w-4 h-4 text-emerald-600" />
          SQL Safety & Security Layers (Defense-in-Depth)
        </div>
        <ul className="space-y-1.5 text-xs text-slate-700">
          {data?.security_layers?.map((sec, i) => (
            <li key={i} className="flex items-start gap-2">
              <span className="w-1.5 h-1.5 rounded-full bg-emerald-500 mt-1.5 shrink-0"></span>
              <span>{sec}</span>
            </li>
          ))}
        </ul>
      </div>

      {/* AI Pipeline */}
      <div className="p-5 bg-white border border-slate-200 rounded-lg shadow-sm space-y-3">
        <div className="flex items-center gap-2 text-slate-900 font-semibold text-sm">
          <Cpu className="w-4 h-4 text-purple-600" />
          Connected AI Pipeline Workflow
        </div>
        <ol className="list-decimal list-inside space-y-1 text-xs text-slate-700">
          {data?.ai_pipeline?.map((step, i) => (
            <li key={i}>{step}</li>
          ))}
        </ol>
      </div>
    </div>
  );
}
