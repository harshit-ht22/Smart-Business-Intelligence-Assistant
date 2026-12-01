"use client";

import { useCallback, useEffect, useState } from "react";
import { Search, BookOpen, Database, Layers } from "lucide-react";
import { api } from "@/lib/api";
import { ColdStartBanner } from "@/components/ColdStartBanner";
import { PageHeader } from "@/components/PageHeader";
import { KPICard } from "@/components/KPICards";

const SAMPLE_QUERIES = [
  "Why does high discount lead to negative profit?",
  "How is profit margin calculated?",
  "Why are Tables loss-making?",
  "Explain seasonal naive vs LSTM forecasting",
];

export default function KnowledgePage() {
  const [stats, setStats] = useState<Record<string, unknown> | null>(null);
  const [categories, setCategories] = useState<string[]>([]);
  const [selectedCategory, setSelectedCategory] = useState("All");
  const [query, setQuery] = useState("Why does high discount lead to negative profit?");
  const [results, setResults] = useState<Array<Record<string, unknown>>>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadStats = useCallback(async () => {
    try {
      const res = await api.getKnowledgeStats();
      setStats(res);
      if (Array.isArray(res.categories)) {
        setCategories(res.categories as string[]);
      }
    } catch {
      // Non-blocking
    }
  }, []);

  const handleSearch = useCallback(
    async (qOverride?: string, catOverride?: string) => {
      const activeQ = (qOverride ?? query).trim();
      const activeCat = catOverride ?? selectedCategory;
      if (!activeQ) return;
      setLoading(true);
      setError(null);
      try {
        const res = await api.searchKnowledge(activeQ, 5, activeCat === "All" ? "" : activeCat);
        setResults(Array.isArray(res.results) ? (res.results as Array<Record<string, unknown>>) : []);
      } catch (err: unknown) {
        setError(err instanceof Error ? err.message : "Knowledge search failed.");
      } finally {
        setLoading(false);
      }
    },
    [query, selectedCategory]
  );

  useEffect(() => {
    loadStats();
    handleSearch("Why does high discount lead to negative profit?", "All");
  }, [loadStats, handleSearch]);

  const health = (stats?.health as Record<string, unknown>) || {};
  const kbStats = (stats?.stats as Record<string, unknown>) || {};

  return (
    <div className="space-y-6">
      <PageHeader
        title="Knowledge Explorer (RAG)"
        subtitle="Semantic retrieval over 36 curated BI domain documents using ChromaDB and CPU all-MiniLM-L6-v2 embeddings."
        badge="Vector Store Active"
        badgeTone="emerald"
      />

      <ColdStartBanner error={error} onRetry={() => handleSearch()} isRetrying={loading} />

      {/* Vector DB Summary */}
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
        <KPICard
          label="Knowledge Documents"
          value={String(kbStats.document_count ?? 36)}
          subValue={`${categories.length || 5} curated domain topics`}
          icon={BookOpen}
        />
        <KPICard
          label="Indexed Vector Chunks"
          value={String(health.chunk_count ?? 62)}
          subValue="Persistent ChromaDB store"
          icon={Layers}
          trend="up"
        />
        <KPICard
          label="Embedding Model"
          value="MiniLM-L6-v2"
          subValue="384-dim normalized CPU vectors"
          icon={Database}
        />
      </div>

      {/* Search & Category Filters */}
      <div className="saas-card p-4 space-y-3">
        <form
          onSubmit={(e) => {
            e.preventDefault();
            handleSearch();
          }}
          className="flex flex-col sm:flex-row gap-2"
        >
          <div className="relative flex-1">
            <Search className="w-4 h-4 absolute left-3 top-2.5 text-slate-400" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search business metrics, policies, or forecasting guidelines..."
              className="w-full pl-9 pr-4 py-2 bg-slate-50 border border-slate-200 rounded-lg text-xs text-slate-900 focus:outline-none focus:ring-2 focus:ring-blue-500/20 focus:border-blue-500"
            />
          </div>
          <button type="submit" disabled={loading} className="btn-primary px-5">
            {loading ? "Searching..." : "Semantic Search"}
          </button>
        </form>

        {/* Category Pills + Sample Prompts */}
        <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
          <div className="flex flex-wrap items-center gap-1.5">
            {["All", ...categories].map((cat) => (
              <button
                key={cat}
                type="button"
                onClick={() => {
                  setSelectedCategory(cat);
                  handleSearch(query, cat);
                }}
                className={`px-2.5 py-1 rounded-md text-[11px] font-semibold transition-colors ${
                  selectedCategory === cat
                    ? "bg-slate-900 text-white"
                    : "bg-slate-100 text-slate-600 hover:bg-slate-200"
                }`}
              >
                {cat}
              </button>
            ))}
          </div>

          <div className="flex flex-wrap gap-1.5">
            {SAMPLE_QUERIES.map((sq, idx) => (
              <button
                key={idx}
                type="button"
                onClick={() => {
                  setQuery(sq);
                  handleSearch(sq, selectedCategory);
                }}
                className="text-[11px] px-2.5 py-1 rounded-full border border-slate-200 bg-white hover:bg-blue-50 hover:text-blue-700 text-slate-600 transition-colors"
              >
                {sq}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Results List */}
      <div className="space-y-3">
        <h3 className="font-semibold text-slate-900 text-sm">
          Retrieved Chunks ({results.length})
        </h3>
        {results.length > 0 ? (
          results.map((r, idx) => {
            const sim = Number(r.cosine_similarity || 0);
            const pct = Math.max(0, Math.min(100, Math.round(sim * 100)));
            return (
              <div key={idx} className="saas-card p-4 sm:p-5 space-y-2.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="font-semibold text-blue-700 text-sm flex items-center gap-1.5">
                    <BookOpen className="w-4 h-4 shrink-0" />
                    {String(r.document_title || r.title || "Knowledge Document")}
                  </span>
                  <div className="flex items-center gap-2 text-[11px]">
                    <div className="w-20 h-1.5 bg-slate-100 rounded-full overflow-hidden">
                      <div className="h-full bg-emerald-500 rounded-full" style={{ width: `${pct}%` }} />
                    </div>
                    <span className="px-2 py-0.5 bg-emerald-50 text-emerald-700 border border-emerald-200 rounded font-mono font-semibold">
                      cos={sim.toFixed(3)}
                    </span>
                  </div>
                </div>
                <p className="text-xs text-slate-700 leading-relaxed whitespace-pre-wrap">
                  {String(r.chunk_text || r.text || "")}
                </p>
                <div className="flex flex-wrap items-center gap-3 pt-2 text-[11px] text-slate-400 border-t border-slate-100">
                  <span className="px-2 py-0.5 rounded bg-slate-100 text-slate-600 font-medium">
                    Category: {String(r.category || "General")}
                  </span>
                  <span className="font-mono">Chunk ID: {String(r.chunk_id || idx)}</span>
                </div>
              </div>
            );
          })
        ) : (
          <div className="saas-card p-8 text-center text-slate-400 text-xs">
            {loading ? "Retrieving matching vector embeddings..." : "No matching chunks found above threshold."}
          </div>
        )}
      </div>
    </div>
  );
}
