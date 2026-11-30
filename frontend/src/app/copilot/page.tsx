"use client";

import { useState } from "react";
import { Send, Bot, User, CheckCircle2, AlertTriangle, ShieldCheck } from "lucide-react";
import { api } from "@/lib/api";
import { ColdStartBanner } from "@/components/ColdStartBanner";

interface Message {
  role: "user" | "assistant";
  content: string;
  evidence?: Array<{ label: string; value: string }>;
  limitations?: string[];
  recommendations?: Array<{ action: string; rationale: string; priority: string }>;
  verifiedStatus?: string;
}

const STARTER_QUESTIONS = [
  "What is our total revenue and profit?",
  "Which region is the most profitable?",
  "Why did revenue spike in November 2017?",
  "How can Furniture profitability improve?",
  "Find unusual sales spikes in 2017.",
];

export default function CopilotPage() {
  const [messages, setMessages] = useState<Message[]>([
    {
      role: "assistant",
      content:
        "Hello! I am your SmartBI Copilot. Ask any business question about sales, profitability, regions, forecasts, anomalies, or root causes. Every number I provide is verified against SQLite database evidence.",
    },
  ]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleSend = async (questionText?: string) => {
    const q = questionText || input.trim();
    if (!q || loading) return;

    setInput("");
    setError(null);
    const userMsg: Message = { role: "user", content: q };
    setMessages((prev) => [...prev, userMsg]);
    setLoading(true);

    try {
      const res = await api.askCopilot({ question: q, use_gemini: true });
      const assistantMsg: Message = {
        role: "assistant",
        content: (res.detailed_explanation as string) || (res.executive_summary as string) || "Analysis complete.",
        evidence: Array.isArray(res.verified_numerical_findings)
          ? res.verified_numerical_findings.map((f: Record<string, unknown>) => ({
              label: String(f.metric_name || f.claim || "Metric"),
              value: String(f.actual_value || f.number || ""),
            }))
          : [],
        limitations: Array.isArray(res.limitations) ? (res.limitations as string[]) : [],
        recommendations: Array.isArray(res.recommendations)
          ? (res.recommendations as Array<{ action: string; rationale: string; priority: string }>)
          : [],
        verifiedStatus: (res.response_status as string) || "SUCCESS",
      };
      setMessages((prev) => [...prev, assistantMsg]);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Failed to generate copilot response.");
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content:
            "I encountered a temporary connectivity issue connecting to the AI service. If the free-tier backend was sleeping, please retry your question in a moment.",
        },
      ]);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold text-slate-900">AI Business Copilot</h1>
        <p className="text-sm text-slate-500 mt-0.5">
          Ask questions in natural language. Powered by Text-to-SQL, SQLite validation, ML models, RAG, and Gemini.
        </p>
      </div>

      <ColdStartBanner error={error} onRetry={() => handleSend(messages[messages.length - 1]?.content)} />

      {/* Starter Questions */}
      <div className="flex flex-wrap gap-2">
        {STARTER_QUESTIONS.map((sq, i) => (
          <button
            key={i}
            onClick={() => handleSend(sq)}
            disabled={loading}
            className="text-xs bg-white hover:bg-slate-50 border border-slate-200 text-slate-700 px-3 py-1.5 rounded-full transition-colors disabled:opacity-50"
          >
            {sq}
          </button>
        ))}
      </div>

      {/* Chat Messages */}
      <div className="p-6 bg-white border border-slate-200 rounded-lg shadow-sm min-h-[440px] max-h-[600px] overflow-y-auto space-y-4 flex flex-col">
        {messages.map((m, idx) => (
          <div
            key={idx}
            className={`flex gap-3 max-w-3xl ${
              m.role === "user" ? "ml-auto flex-row-reverse" : "mr-auto"
            }`}
          >
            <div
              className={`w-8 h-8 rounded-full flex items-center justify-center shrink-0 text-white text-xs ${
                m.role === "user" ? "bg-slate-700" : "bg-blue-600"
              }`}
            >
              {m.role === "user" ? <User className="w-4 h-4" /> : <Bot className="w-4 h-4" />}
            </div>
            <div
              className={`p-4 rounded-lg text-sm leading-relaxed ${
                m.role === "user"
                  ? "bg-blue-600 text-white"
                  : "bg-slate-50 border border-slate-200 text-slate-800"
              }`}
            >
              <div className="whitespace-pre-wrap">{m.content}</div>

              {/* Verified Evidence Findings */}
              {m.evidence && m.evidence.length > 0 && (
                <div className="mt-3 pt-3 border-t border-slate-200/60">
                  <div className="flex items-center gap-1.5 text-xs font-semibold text-emerald-700 mb-1.5">
                    <ShieldCheck className="w-3.5 h-3.5" />
                    Verified Numerical Findings
                  </div>
                  <div className="grid grid-cols-2 gap-1.5 text-xs">
                    {m.evidence.map((ev, i) => (
                      <div key={i} className="p-1.5 bg-white border border-emerald-100 rounded text-slate-700">
                        <span className="font-medium text-slate-900">{ev.label}:</span> {ev.value}
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {/* Recommendations */}
              {m.recommendations && m.recommendations.length > 0 && (
                <div className="mt-3 pt-3 border-t border-slate-200/60">
                  <div className="text-xs font-semibold text-blue-700 mb-1.5">Actionable Recommendations:</div>
                  <ul className="space-y-1 text-xs">
                    {m.recommendations.map((rec, i) => (
                      <li key={i} className="bg-white p-2 border border-blue-100 rounded">
                        <span className="font-semibold text-slate-900">{rec.action}:</span> {rec.rationale}
                      </li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
          </div>
        ))}
        {loading && (
          <div className="flex items-center gap-2 text-xs text-slate-400">
            <Bot className="w-4 h-4 animate-spin text-blue-600" />
            Analyzing verified SQLite database evidence...
          </div>
        )}
      </div>

      {/* Input Box */}
      <form
        onSubmit={(e) => {
          e.preventDefault();
          handleSend();
        }}
        className="flex gap-2"
      >
        <input
          type="text"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Ask a question (e.g. Which product had the largest loss in Furniture?)..."
          className="flex-1 px-4 py-2.5 bg-white border border-slate-300 rounded-lg text-sm focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-transparent"
          disabled={loading}
        />
        <button
          type="submit"
          disabled={loading || !input.trim()}
          className="px-5 py-2.5 bg-blue-600 hover:bg-blue-700 text-white rounded-lg text-sm font-medium transition-colors flex items-center gap-1.5 disabled:opacity-50"
        >
          <Send className="w-4 h-4" />
          Ask
        </button>
      </form>
    </div>
  );
}
