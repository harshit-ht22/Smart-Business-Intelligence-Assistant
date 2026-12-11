"use client";

import { AlertCircle, RefreshCw } from "lucide-react";

interface ColdStartBannerProps {
  error?: string | null;
  onRetry?: () => void;
  isRetrying?: boolean;
}

export function ColdStartBanner({ error, onRetry, isRetrying }: ColdStartBannerProps) {
  if (!error) return null;

  const isMissingEnv = error.includes("NEXT_PUBLIC_API_BASE_URL");

  return (
    <div className="mb-6 p-4 bg-amber-50 border border-amber-200 rounded-xl text-amber-900 flex items-start justify-between gap-4">
      <div className="flex items-start gap-3">
        <AlertCircle className="w-5 h-5 text-amber-600 shrink-0 mt-0.5" />
        <div>
          <h4 className="font-semibold text-sm">
            {isMissingEnv ? "Backend URL Configuration Needed on Vercel" : "Backend Service Notice"}
          </h4>
          <p className="text-xs text-amber-800 mt-0.5 leading-relaxed">
            {isMissingEnv
              ? error
              : error.includes("503") || error.includes("waking up")
              ? "The FastAPI backend on Hugging Face Spaces (free tier) may be waking up from sleep (~20–45 seconds). Please retry shortly."
              : error}
          </p>
        </div>
      </div>
      {onRetry && !isMissingEnv && (
        <button
          onClick={onRetry}
          disabled={isRetrying}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-semibold bg-amber-100 hover:bg-amber-200 text-amber-900 rounded-lg transition-colors shrink-0 disabled:opacity-50"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${isRetrying ? "animate-spin" : ""}`} />
          {isRetrying ? "Retrying..." : "Retry"}
        </button>
      )}
    </div>
  );
}
