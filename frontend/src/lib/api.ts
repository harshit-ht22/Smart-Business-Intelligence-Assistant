/**
 * Universal API client for SmartBI backend with graceful cold-start handling.
 */

const API_BASE = (
  process.env.NEXT_PUBLIC_API_BASE_URL || "http://127.0.0.1:7860"
).replace(/\/$/, "");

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
  retries = 2,
  delayMs = 1500
): Promise<T> {
  const url = `${API_BASE}${endpoint}`;
  try {
    const res = await fetch(url, {
      ...options,
      headers: {
        "Content-Type": "application/json",
        ...(options.headers || {}),
      },
      cache: "no-store",
    });

    if (!res.ok) {
      if ((res.status === 503 || res.status === 502 || res.status === 504) && retries > 0) {
        await new Promise((resolve) => setTimeout(resolve, delayMs));
        return fetchWithRetry<T>(endpoint, options, retries - 1, delayMs * 2);
      }
      const errorData = await res.json().catch(() => ({ detail: res.statusText }));
      throw new APIError(errorData.detail || "API request failed", res.status);
    }

    return await res.json();
  } catch (err: unknown) {
    if (err instanceof APIError) {
      throw err;
    }
    if (retries > 0) {
      await new Promise((resolve) => setTimeout(resolve, delayMs));
      return fetchWithRetry<T>(endpoint, options, retries - 1, delayMs * 2);
    }
    throw new APIError(
      err instanceof Error
        ? err.message
        : "Cannot reach backend. The service may be waking up from sleep.",
      503
    );
  }
}

export const api = {
  getHealth: () => fetchWithRetry<import("./types").SystemHealthData>("/health"),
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
