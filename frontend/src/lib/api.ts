/**
 * Universal API client for SmartBI backend with graceful cold-start handling.
 */

export const API_BASE = (
  process.env.NEXT_PUBLIC_API_BASE_URL || "http://127.0.0.1:7860"
).replace(/\/$/, "");

export function isBackendUrlUnconfigured(): boolean {
  if (typeof window === "undefined") return false;
  const isHttpsPage = window.location.protocol === "https:";
  const pointsToLocalhost = /^http:\/\/(127\.0\.0\.1|localhost)(:\d+)?$/i.test(API_BASE);
  return isHttpsPage && pointsToLocalhost;
}

export class APIError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.status = status;
    this.name = "APIError";
  }
}

export async function fetchWithRetry<T>(
  endpoint: string,
  options: RequestInit = {},
  retries = 3,
  delayMs = 2000
): Promise<T> {
  if (isBackendUrlUnconfigured()) {
    throw new APIError(
      "NEXT_PUBLIC_API_BASE_URL is not configured in Vercel Environment Variables (currently pointing to localhost). Deploy the FastAPI backend to Hugging Face Spaces, set NEXT_PUBLIC_API_BASE_URL in Vercel, and redeploy.",
      503
    );
  }

  const url = `${API_BASE}${endpoint}`;
  const isPost = (options.method || "GET").toUpperCase() === "POST";
  const timeoutMs = isPost ? 45000 : 25000;
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);

  try {
    const res = await fetch(url, {
      ...options,
      signal: controller.signal,
      headers: {
        "Content-Type": "application/json",
        ...(options.headers || {}),
      },
      cache: "no-store",
    });
    clearTimeout(timer);

    if (!res.ok) {
      if ((res.status === 503 || res.status === 502 || res.status === 504) && retries > 0) {
        await new Promise((resolve) => setTimeout(resolve, delayMs));
        return fetchWithRetry<T>(endpoint, options, retries - 1, delayMs * 1.5);
      }
      const errorData = await res.json().catch(() => ({ detail: res.statusText }));
      throw new APIError(errorData.detail || "API request failed", res.status);
    }

    return await res.json();
  } catch (err: unknown) {
    clearTimeout(timer);
    if (err instanceof APIError) {
      throw err;
    }
    if (retries > 0) {
      await new Promise((resolve) => setTimeout(resolve, delayMs));
      return fetchWithRetry<T>(endpoint, options, retries - 1, delayMs * 1.5);
    }
    throw new APIError(
      err instanceof Error && err.name !== "AbortError"
        ? `Cannot reach backend (${err.message}). The Hugging Face Space may be waking up from sleep (~20–45s).`
        : "Backend request timed out while waking up from free-tier sleep (~20–45s). Please retry.",
      503
    );
  }
}

export const api = {
  getHealth: () => fetchWithRetry<import("./types").SystemHealthData>("/health", {}, 2, 2000),
  getFilters: () => fetchWithRetry<Record<string, unknown>>("/api/v1/filters"),
  getOverview: (params = "") =>
    fetchWithRetry<import("./types").OverviewBundle>(`/api/v1/overview${params ? `?${params}` : ""}`),
  getAnalytics: (params = "") =>
    fetchWithRetry<Record<string, unknown>>(`/api/v1/analytics${params ? `?${params}` : ""}`),
  getForecasting: (model = "", horizon = 6) =>
    fetchWithRetry<import("./types").ForecastingBundle>(
      `/api/v1/forecasting?horizon=${horizon}${model ? `&model_name=${model}` : ""}`
    ),
  getAnomalies: (model = "", params = "") =>
    fetchWithRetry<import("./types").AnomalyBundle>(
      `/api/v1/anomalies?${params}${model ? `&model_name=${model}` : ""}`
    ),
  runInvestigation: (payload: unknown) =>
    fetchWithRetry<Record<string, unknown>>("/api/v1/investigator", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  getKnowledgeStats: () => fetchWithRetry<Record<string, unknown>>("/api/v1/knowledge/stats"),
  searchKnowledge: (query: string, topK = 5, category = "") =>
    fetchWithRetry<Record<string, unknown>>(
      `/api/v1/knowledge/search?q=${encodeURIComponent(query)}&top_k=${topK}${category ? `&category=${encodeURIComponent(category)}` : ""}`
    ),
  askCopilot: (payload: { question: string; session_id?: string; use_gemini?: boolean }) =>
    fetchWithRetry<Record<string, unknown>>("/api/v1/copilot", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  getEvaluationArtifacts: () => fetchWithRetry<Record<string, unknown>>("/api/v1/evaluation"),
  getTables: (table = "orders", page = 1, pageSize = 25) =>
    fetchWithRetry<Record<string, unknown>>(
      `/api/v1/data/tables?table=${table}&page=${page}&page_size=${pageSize}`
    ),
  runSQL: (sql: string) =>
    fetchWithRetry<Record<string, unknown>>("/api/v1/data/query", {
      method: "POST",
      body: JSON.stringify({ sql }),
    }),
  getSystemHealthDetails: () => fetchWithRetry<Record<string, unknown>>("/api/v1/system/health"),
  probeGemini: () =>
    fetchWithRetry<Record<string, unknown>>("/api/v1/system/probe-gemini", {
      method: "POST",
      body: JSON.stringify({ confirm: true }),
    }),
  getAbout: () => fetchWithRetry<import("./types").AboutMetadata>("/api/v1/about"),
};
