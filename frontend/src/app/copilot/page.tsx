"use client";

import { useState } from "react";
import {
  Send,
  Bot,
  User,
  ShieldCheck,
  RotateCcw,
  Copy,
  Check,
  Database,
  BookOpen,
  Sparkles,
  ChevronDown,
  ChevronUp,
} from "lucide-react";
import { api } from "@/lib/api";
import { ColdStartBanner } from "@/components/ColdStartBanner";
import { PageHeader } from "@/components/PageHeader";

interface Message {
  role: "user" | "assistant";
  content: string;
  summary?: string;
  intent?: string;
  evidence?: Array<{ label: string; value: string }>;
  sqlRefs?: Array<{ description?: string; sql?: string }>;
  citations?: Array<{ title?: string; category?: string }>;
  limitations?: string[];
  recommendations?: Array<{ action: string; rationale: string; priority: string }>;
  verifiedStatus?: string;
  latencyMs?: number;
}

const STARTER_QUESTIONS = [
  "What is our total revenue and profit?",
  "Which region is the most profitable?",
  "Why did revenue spike in November 2017?",
  "How can Furniture profitability improve?",
  "Predict sales for the next three months.",
  "Find unusual sales spikes in 2017.",
];

export default function CopilotPage() {
  const [messages, setMessages] = useState<Message[]>([
    {
      role: "assistant",
      content:
        "Hello! I am your SmartBI Copilot. Ask any business question about revenue, profitability, regions, forecasts, anomalies, or root causes. Every number I state is automatically cross-checked against verified SQLite evidence.",
      verifiedStatus: "READY",
    },
  ]);
  const [input, setInput] = useState("");
  const [useGemini, setUseGemini] = useState(true);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [copiedIdx, setCopiedIdx] = useState<number | null>(null);
  const [expandedSqlIdx, setExpandedSqlIdx] = useState<number | null>(null);

  const resetChat = () => {
    setMessages([
      {
        role: "assistant",
        content:
          "Conversation reset. Ask a new question about Superstore sales, forecasting, anomalies, or root causes.",
        verifiedStatus: "READY",
      },
    ]);
    setError(null);
  };

  const copyText = async (text: string, idx: number) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedIdx(idx);
      setTimeout(() => setCopiedIdx(null), 1500);
    } catch {
      // Clipboard unsupported
    }
  };

  const handleSend = async (questionText?: string) => {
    const q = (questionText ?? input).trim();
    if (!q || loading) return;

    if (!questionText) setInput("");
    setError(null);
    setMessages((prev) => [...prev, { role: "user", content: q }]);
    setLoading(true);

    try {
      const res = await api.askCopilot({ question: q, use_gemini: useGemini });
      const assistantMsg: Message = {
        role: "assistant",
        summary: String(res.executive_summary || ""),
        content:
          (res.detailed_explanation as string) ||
          (res.executive_summary as string) ||
          "Analysis complete.",
        intent: String(res.detected_intent || ""),
        evidence: Array.isArray(res.verified_numerical_findings)
          ? res.verified_numerical_findings.map((f: Record<string, unknown>) => ({
              label: String(f.metric_name || f.claim || f.label || "Verified Metric"),
              value: String(f.actual_value || f.value || f.number || ""),
            }))
          : [],
        sqlRefs: Array.isArray(res.sql_references)
          ? (res.sql_references as Array<{ description?: string; sql?: string }>)
          : [],
        citations: Array.isArray(res.retrieved_knowledge_citations)
          ? res.retrieved_knowledge_citations.map((c: Record<string, unknown>) => ({
              title: String(c.document_title || c.document_id || "Knowledge Doc"),
              category: String(c.category || ""),
            }))
          : [],
        limitations: Array.isArray(res.limitations) ? (res.limitations as string[]) : [],
        recommendations: Array.isArray(res.recommendations)
          ? (res.recommendations as Array<{ action: string; rationale: string; priority: string }>)
          : [],
        verifiedStatus: String(res.response_status || "SUCCESS"),
        latencyMs: Number(res.total_response_latency_ms || 0),
      };
      setMessages((prev) => [...prev, assistantMsg]);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Failed to generate copilot response.");
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content:
            "Temporary connectivity issue reaching the backend service. If Hugging Face Space was waking up, please retry in a few seconds.",
          verifiedStatus: "ERROR",
        },
      ]);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-5">
      <PageHeader
        title="AI Business Copilot"
        subtitle="Unified orchestrator routing natural language queries to Text-to-SQL, Analytics, LSTM, 1D-CNN, Investigator & RAG."
        badge="Evidence Checked"
        badgeTone="blue"
        actions={
          <>
            <button
              type="button"
              onClick={() => setUseGemini((v) => !v)}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold border transition-colors ${
                useGemini
                  ? "bg-blue-50 text-blue-700 border-blue-200 hover:bg-blue-100"
                  : "bg-slate-100 text-slate-700 border-slate-200 hover:bg-slate-200"
              }`}
              title="Toggle between Gemini LLM narration and fast offline deterministic synthesis"
            >
              <Sparkles className="w-3.5 h-3.5" />
              <span>{useGemini ? "Mode: Gemini Grounded" : "Mode: Offline Deterministic"}</span>
            </button>
            <button type="button" onClick={resetChat} className="btn-secondary">
              <RotateCcw className="w-3.5 h-3.5" />
              <span>New Chat</span>
            </button>
          </>
        }
      />

      <ColdStartBanner
        error={error}
        onRetry={() => {
          const lastUser = [...messages].reverse().find((m) => m.role === "user");
          if (lastUser) handleSend(lastUser.content);
        }}
        isRetrying={loading}
      />

      {/* Quick Prompts Library */}
      <div className="saas-card p-3 sm:px-4">
        <div className="text-[11px] font-semibold text-slate-400 uppercase tracking-wider mb-2">
          Quick Investigation & BI Prompts
        </div>
        <div className="flex flex-wrap gap-2">
          {STARTER_QUESTIONS.map((sq, i) => (
            <button
              key={i}
              type="button"
              onClick={() => handleSend(sq)}
              disabled={loading}
              className="text-xs bg-slate-50 hover:bg-blue-50 hover:text-blue-700 hover:border-blue-200 border border-slate-200 text-slate-700 px-3 py-1.5 rounded-full font-medium transition-colors disabled:opacity-50"
            >
              {sq}
            </button>
          ))}
        </div>
      </div>

      {/* Chat Stream */}
      <div className="saas-card p-4 sm:p-6 min-h-[430px] max-h-[600px] overflow-y-auto space-y-5 flex flex-col">
        {messages.map((m, idx) => (
          <div
            key={idx}
            className={`flex gap-3 max-w-4xl ${
              m.role === "user" ? "ml-auto flex-row-reverse" : "mr-auto w-full"
            }`}
          >
            <div
              className={`w-8 h-8 rounded-full flex items-center justify-center shrink-0 text-white shadow-sm ${
                m.role === "user" ? "bg-slate-800" : "bg-blue-600"
              }`}
            >
              {m.role === "user" ? <User className="w-4 h-4" /> : <Bot className="w-4 h-4" />}
            </div>

            <div
              className={`p-4 rounded-xl text-sm leading-relaxed flex-1 ${
                m.role === "user"
                  ? "bg-slate-900 text-white"
                  : "bg-slate-50/90 border border-slate-200 text-slate-800"
              }`}
            >
              {/* Assistant Metadata Strip */}
              {m.role === "assistant" && (
                <div className="flex flex-wrap items-center justify-between gap-2 pb-2.5 mb-2.5 border-b border-slate-200/80 text-[11px]">
                  <div className="flex flex-wrap items-center gap-2">
                    {m.verifiedStatus && (
                      <span
                        className={`inline-flex items-center gap-1 px-2 py-0.5 rounded font-semibold ${
                          m.verifiedStatus.includes("SUCCESS") || m.verifiedStatus === "READY"
                            ? "bg-emerald-50 text-emerald-700 border border-emerald-200"
                            : "bg-amber-50 text-amber-800 border border-amber-200"
                        }`}
                      >
                        <ShieldCheck className="w-3 h-3" />
                        {m.verifiedStatus}
                      </span>
                    )}
                    {m.intent && (
                      <span className="px-2 py-0.5 rounded bg-white border border-slate-200 text-slate-600 font-mono text-[10px]">
                        Intent: {m.intent}
                      </span>
                    )}
                    {m.latencyMs ? (
                      <span className="text-slate-400 tabular-nums">{m.latencyMs.toFixed(0)} ms</span>
                    ) : null}
                  </div>
                  <button
                    type="button"
                    onClick={() => copyText(m.content, idx)}
                    className="inline-flex items-center gap-1 text-slate-400 hover:text-slate-700"
                  >
                    {copiedIdx === idx ? <Check className="w-3.5 h-3.5 text-emerald-600" /> : <Copy className="w-3.5 h-3.5" />}
                    <span>{copiedIdx === idx ? "Copied" : "Copy"}</span>
                  </button>
                </div>
              )}

              <div className="whitespace-pre-wrap text-[13.5px]">{m.content}</div>

              {/* Verified Numerical Findings */}
              {m.evidence && m.evidence.length > 0 && (
                <div className="mt-4 pt-3 border-t border-slate-200/80">
                  <div className="flex items-center gap-1.5 text-xs font-semibold text-emerald-700 mb-2">
                    <ShieldCheck className="w-3.5 h-3.5" />
                    <span>Verified Numerical Findings (Database Evidence)</span>
                  </div>
                  <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2 text-xs tabular-nums">
                    {m.evidence.map((ev, i) => (
                      <div key={i} className="p-2 bg-white border border-emerald-200/70 rounded-lg">
                        <span className="text-slate-500 block text-[10px] uppercase font-semibold">{ev.label}</span>
                        <span className="font-bold text-slate-900">{ev.value}</span>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {/* Actionable Recommendations */}
              {m.recommendations && m.recommendations.length > 0 && (
                <div className="mt-4 pt-3 border-t border-slate-200/80">
                  <div className="text-xs font-semibold text-blue-700 mb-2">Evidence-Backed Recommendations</div>
                  <div className="space-y-1.5 text-xs">
                    {m.recommendations.map((rec, i) => (
                      <div key={i} className="bg-white p-2.5 border border-blue-100 rounded-lg flex items-start justify-between gap-2">
                        <div>
                          <span className="font-semibold text-slate-900">{rec.action}: </span>
                          <span className="text-slate-600">{rec.rationale}</span>
                        </div>
                        <span className="px-1.5 py-0.5 rounded bg-blue-50 text-blue-700 font-semibold text-[10px] shrink-0">
                          {rec.priority}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {/* Expandable SQL & RAG Citations */}
              {((m.sqlRefs && m.sqlRefs.length > 0) || (m.citations && m.citations.length > 0)) && (
                <div className="mt-3 pt-2.5 border-t border-slate-200/80">
                  <button
                    type="button"
                    onClick={() => setExpandedSqlIdx(expandedSqlIdx === idx ? null : idx)}
                    className="inline-flex items-center gap-1.5 text-[11px] font-semibold text-slate-500 hover:text-slate-800"
                  >
                    <Database className="w-3.5 h-3.5" />
                    <span>
                      Inspect Provenance ({m.sqlRefs?.length || 0} SQL Refs · {m.citations?.length || 0} RAG Citations)
                    </span>
                    {expandedSqlIdx === idx ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
                  </button>

                  {expandedSqlIdx === idx && (
                    <div className="mt-2.5 space-y-2 text-xs">
                      {m.sqlRefs?.map((ref, i) => (
                        <div key={i} className="bg-slate-900 text-emerald-300 p-2.5 rounded-lg font-mono text-[11px] overflow-x-auto">
                          {ref.description && <div className="text-slate-400 mb-1">-- {ref.description}</div>}
                          <div>{ref.sql}</div>
                        </div>
                      ))}
                      {m.citations && m.citations.length > 0 && (
                        <div className="flex flex-wrap gap-1.5 pt-1">
                          {m.citations.map((c, i) => (
                            <span
                              key={i}
                              className="inline-flex items-center gap-1 px-2 py-1 rounded bg-white border border-slate-200 text-[11px] text-slate-700"
                            >
                              <BookOpen className="w-3 h-3 text-blue-600" />
                              {c.title}
                            </span>
                          ))}
                        </div>
                      )}
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>
        ))}

        {loading && (
          <div className="flex items-center gap-2.5 text-xs font-medium text-blue-700 bg-blue-50 border border-blue-100 px-3.5 py-2.5 rounded-lg w-fit">
            <Bot className="w-4 h-4 animate-spin" />
            <span>Classifying intent, executing validated SQL & checking numerical provenance...</span>
          </div>
        )}
      </div>

      {/* Prompt Composer */}
      <form
        onSubmit={(e) => {
          e.preventDefault();
          handleSend();
        }}
        className="saas-card p-2 flex items-center gap-2"
      >
        <input
          type="text"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Ask any business intelligence question (e.g. Which state had the worst Furniture loss in 2017?)..."
          className="flex-1 px-3.5 py-2 bg-transparent text-sm text-slate-900 placeholder:text-slate-400 focus:outline-none"
          disabled={loading}
        />
        <button type="submit" disabled={loading || !input.trim()} className="btn-primary py-2.5 px-4">
          <Send className="w-3.5 h-3.5" />
          <span>Send</span>
        </button>
      </form>
    </div>
  );
}
