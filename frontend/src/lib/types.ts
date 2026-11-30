/**
 * TypeScript types matching SmartBI backend API contracts.
 */

export interface KPISummary {
  total_revenue: number;
  total_profit: number;
  profit_margin_pct: number;
  total_orders: number;
  total_customers: number;
  total_products_sold: number;
  total_quantity: number;
  average_order_value: number;
  average_line_item_discount: number;
  revenue_growth_pct?: number | null;
  profit_growth_pct?: number | null;
  comparison_note?: string | null;
}

export interface MonthlyTrend {
  year_month: string;
  sales: number;
  profit: number;
  profit_margin_pct: number;
  order_count: number;
  quantity: number;
  growth_rate_pct?: number | null;
}

export interface CategoryPerformance {
  category: string;
  revenue: number;
  profit: number;
  profit_margin_pct: number;
  order_count: number;
  quantity: number;
}

export interface SubCategoryPerformance {
  category: string;
  sub_category: string;
  revenue: number;
  profit: number;
  profit_margin_pct: number;
  order_count: number;
}

export interface RegionPerformance {
  region: string;
  revenue: number;
  profit: number;
  profit_margin_pct: number;
  order_count: number;
}

export interface ProductPerformance {
  product_id: string;
  product_name: string;
  category: string;
  sub_category: string;
  revenue: number;
  profit: number;
  profit_margin_pct: number;
  quantity?: number;
}

export interface OverviewBundle {
  kpis: KPISummary;
  monthly_trends: MonthlyTrend[];
  extremes: {
    highest_revenue_month?: string;
    highest_revenue?: number;
    lowest_revenue_month?: string;
    lowest_revenue?: number;
    highest_profit_month?: string;
    highest_profit?: number;
    lowest_profit_month?: string;
    lowest_profit?: number;
  };
  categories: CategoryPerformance[];
  regions: RegionPerformance[];
  top_products: ProductPerformance[];
  loss_making_products: ProductPerformance[];
  anomaly_summary: {
    model_name: string;
    n_scored_days: number;
    n_potential_anomalies: number;
    potential_anomaly_rate_pct?: number;
  };
  forecast_recommended_model: string;
}

export interface ForecastRecord {
  forecast_period: string;
  predicted_sales: number;
  model_name: string;
  origin_period: string;
  step: number;
  is_hypothetical_projection: boolean;
}

export interface ForecastingBundle {
  selected_model: string;
  recommended_model: string;
  recommendation_reason: string;
  available_models: string[];
  horizon: number;
  metadata: Record<string, unknown>;
  evaluation_metrics: Record<string, unknown>;
  historical_series: Array<{ year_month: string; sales: number }>;
  forecast_series: ForecastRecord[];
  note: string;
}

export interface AnomalyRecord {
  order_date: string;
  actual_sales: number;
  anomaly_score: number;
  threshold: number;
  severity: string;
  direction?: string;
  is_anomaly: boolean;
  model_name: string;
  reconstructed_sales?: number | null;
}

export interface AnomalyBundle {
  selected_model: string;
  recommended_model: string;
  recommendation_reason: string;
  available_models: string[];
  thresholds: Record<string, unknown>;
  evaluation_metrics: Record<string, unknown>;
  n_scored_days: number;
  n_potential_anomalies: number;
  scored_series: AnomalyRecord[];
  flagged_anomalies: AnomalyRecord[];
  synthetic_note: string;
}

export interface SystemHealthData {
  status: string;
  database_ready: boolean;
  lstm_ready: boolean;
  cnn_ready: boolean;
  rag_ready: boolean;
  rag_chunks: number;
  gemini_configured: boolean;
  gemini_model: string;
  sql_max_rows: number;
  sql_timeout_seconds: number;
  gemini_quota?: {
    date: string;
    used_today: number;
    max_daily_calls: number;
  };
}

export interface AboutMetadata {
  project_name: string;
  academic_focus: string;
  dataset: {
    name: string;
    date_range: string;
    order_items: number;
    orders: number;
    customers: number;
    products: number;
    locations: number;
    total_sales: number;
    total_profit: number;
    profit_margin_pct: number;
  };
  normalization: Array<{ form: string; detail: string }>;
  security_layers: string[];
  ai_pipeline: string[];
}
