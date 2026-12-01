"use client";

import { RotateCcw, RefreshCw, SlidersHorizontal } from "lucide-react";

export interface AnalyticsFilterState {
  year: string;
  category: string;
  region: string;
  segment: string;
}

interface FilterBarProps {
  filters: AnalyticsFilterState;
  onChange: (next: AnalyticsFilterState) => void;
  onReset: () => void;
  onRefresh: () => void;
  loading?: boolean;
}

export function buildFilterQueryString(filters: AnalyticsFilterState): string {
  const params = new URLSearchParams();
  if (filters.year !== "All") {
    params.set("start_date", `${filters.year}-01-01`);
    params.set("end_date", `${filters.year}-12-31`);
  }
  if (filters.category !== "All") params.set("category", filters.category);
  if (filters.region !== "All") params.set("region", filters.region);
  if (filters.segment !== "All") params.set("segment", filters.segment);
  return params.toString();
}

export function FilterBar({ filters, onChange, onReset, onRefresh, loading }: FilterBarProps) {
  const hasActive =
    filters.year !== "All" ||
    filters.category !== "All" ||
    filters.region !== "All" ||
    filters.segment !== "All";

  return (
    <div className="saas-card p-3 sm:px-4 flex flex-wrap items-center justify-between gap-3">
      <div className="flex flex-wrap items-center gap-2 sm:gap-3">
        <div className="inline-flex items-center gap-1.5 text-xs font-semibold text-slate-600 pr-1">
          <SlidersHorizontal className="w-3.5 h-3.5 text-blue-600" />
          <span className="hidden sm:inline">Slice Filters:</span>
        </div>

        {/* Year Quick Segmented Selector */}
        <div className="inline-flex rounded-lg bg-slate-100 p-0.5 border border-slate-200/80">
          {["All", "2014", "2015", "2016", "2017"].map((yr) => (
            <button
              key={yr}
              type="button"
              onClick={() => onChange({ ...filters, year: yr })}
              className={`px-2.5 py-1 rounded-md text-[11px] font-semibold transition-all ${
                filters.year === yr
                  ? "bg-white text-slate-900 shadow-sm"
                  : "text-slate-500 hover:text-slate-800"
              }`}
            >
              {yr === "All" ? "All Years" : yr}
            </button>
          ))}
        </div>

        {/* Category Select */}
        <select
          aria-label="Filter by Category"
          value={filters.category}
          onChange={(e) => onChange({ ...filters, category: e.target.value })}
          className="input-select"
        >
          <option value="All">All Categories</option>
          <option value="Technology">Technology</option>
          <option value="Furniture">Furniture</option>
          <option value="Office Supplies">Office Supplies</option>
        </select>

        {/* Region Select */}
        <select
          aria-label="Filter by Region"
          value={filters.region}
          onChange={(e) => onChange({ ...filters, region: e.target.value })}
          className="input-select"
        >
          <option value="All">All Regions</option>
          <option value="West">West</option>
          <option value="East">East</option>
          <option value="Central">Central</option>
          <option value="South">South</option>
        </select>

        {/* Segment Select */}
        <select
          aria-label="Filter by Segment"
          value={filters.segment}
          onChange={(e) => onChange({ ...filters, segment: e.target.value })}
          className="input-select"
        >
          <option value="All">All Segments</option>
          <option value="Consumer">Consumer</option>
          <option value="Corporate">Corporate</option>
          <option value="Home Office">Home Office</option>
        </select>
      </div>

      {/* Action Buttons */}
      <div className="flex items-center gap-2">
        {hasActive && (
          <button type="button" onClick={onReset} className="btn-secondary text-slate-600">
            <RotateCcw className="w-3 h-3" />
            <span>Reset</span>
          </button>
        )}
        <button type="button" onClick={onRefresh} disabled={loading} className="btn-secondary">
          <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin text-blue-600" : ""}`} />
          <span>Refresh</span>
        </button>
      </div>
    </div>
  );
}
