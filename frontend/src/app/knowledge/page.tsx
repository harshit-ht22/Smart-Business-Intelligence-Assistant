"use client";

import { useState, useEffect } from "react";
import { Search, BookOpen, ExternalLink, ShieldCheck } from "lucide-react";
import { api } from "@/lib/api";
import { ColdStartBanner } from "@/components/ColdStartBanner";

export default function KnowledgePage() {
  const [stats, setStats] = useState<Record<string, unknown> | null>(null);
  const [query, setQuery] = useState("Why does high discount lead to negative profit?");
  const [results, setResults] = useState<Array<Record<string, unknown>>>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadStats = async () => {
    try {
      const res = await api.getKnowledgeStats();
      setStats(res);
    } catch (err: unknown) {
      console.warn("Could not load knowledge stats:", err);
    }
  };

  const handleSearch = async () => {
    if (!query.trim() || loading) return;
    setLoading(true);
    setError(null);
    try {
      const res = await api.searchKnowledge(query, 5);
      setResults(Array.isArray(res.results) ? (res.results as Array<Record<string, unknown>>) : []);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Knowledge search failed.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadStats();
    handleSearch();
  }, []);

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold text-slate-900">Knowledge Explorer (RAG)</h1>
        <p className="text-sm text-slate-500 mt-0.5">
          ChromaDB vector database containing 36 business intelligence guides & 62 embedded chunks (`all-MiniLM-L6-v2`).
        </p>
      </div>

      <ColdStartBanner error={error} onRetry={handleSearch} isRetrying={loading} />

      {/* Search Input Bar */}
      <div className="p-4 bg-white border border-slate-200 rounded-lg shadow-sm">
        <form
          onSubmit={(e) => {
            e.preventDefault();
            handleSearch();
          }}
          className="flex gap-2"
        >
          <div className="relative flex-1">
            <Search className="w-4 h-4 absolute left-3 top-3 text-slate-400" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search business domain knowledge (e.g. discount policy, technology margin)..."
              className="w-full pl-9 pr-4 py-2 bg-slate-50 border border-slate-300 rounded-md text-xs text-slate-900 focus:outline-none focus:ring-2 focus:ring-blue-500"
            />
          </div>
          <button
            type="submit"
            disabled={loading}
            className="px-4 py-2 bg-blue-600 hover:bg-blue-700 text-white rounded-md text-xs font-medium transition-colors disabled:opacity-50"
          >
            {loading ? "Searching..." : "Search"}
          </button>
        </form>
      </div>

      {/* Search Results */}
      <div className="space-y-3">
        <h3 className="font-semibold text-slate-900 text-sm">Relevant Knowledge Base Chunks</h3>
        {results.length > 0 ? (
          results.map((r, idx) => (
            <div key={idx} className="p-4 bg-white border border-slate-200 rounded-lg shadow-sm space-y-2">
              <div className="flex items-center justify-between text-xs">
                <span className="font-semibold text-blue-700 flex items-center gap-1.5">
                  <BookOpen className="w-3.5 h-3.5" />
                  {String(r.document_title || r.title || "Document Chunk")}
                </span>
                <span className="px-2 py-0.5 bg-slate-100 text-slate-600 rounded text-[10px] font-mono">
                  Similarity: {Number(r.cosine_similarity || 0.85).toFixed(3)}
                </span>
              </div>
              <p className="text-xs text-slate-700 leading-relaxed whitespace-pre-wrap">
                {String(r.chunk_text || r.text || "")}
              </p>
              <div className="flex items-center gap-3 pt-2 text-[11px] text-slate-400 border-t border-slate-100">
                <span>Category: {String(r.category || "General")}</span>
                <span>Chunk ID: {String(r.chunk_id || idx)}</span>
              </div>
            </div>
          ))
        ) : (
          <div className="p-8 text-center bg-white border border-slate-200 rounded-lg text-slate-400 text-xs">
            {loading ? "Retrieving semantic vectors..." : "No matching knowledge documents found."}
          </div>
        )}
      </div>
    </div>
  );
}
