import type { LucideIcon } from "lucide-react";

interface KPICardProps {
  label: string;
  value: string | number;
  subValue?: string;
  trend?: "up" | "down" | "neutral";
  icon?: LucideIcon;
  loading?: boolean;
}

export function KPICard({ label, value, subValue, trend = "neutral", icon: Icon, loading }: KPICardProps) {
  return (
    <div className="saas-card-interactive p-4 sm:p-5 flex flex-col justify-between">
      <div className="flex items-center justify-between gap-2">
        <p className="text-[11px] font-semibold text-slate-500 uppercase tracking-wider">{label}</p>
        {Icon && (
          <div className="w-7 h-7 rounded-lg bg-slate-50 border border-slate-200/70 flex items-center justify-center text-slate-500">
            <Icon className="w-3.5 h-3.5" />
          </div>
        )}
      </div>

      {loading ? (
        <div className="mt-2.5 space-y-2 animate-pulse">
          <div className="h-7 w-28 bg-slate-200 rounded" />
          <div className="h-3.5 w-24 bg-slate-100 rounded" />
        </div>
      ) : (
        <>
          <p className="text-2xl font-bold text-slate-900 mt-2 tabular-nums tracking-tight">{value}</p>
          {subValue && (
            <div className="mt-2 flex items-center gap-1.5">
              <span
                className={`inline-flex items-center px-2 py-0.5 rounded-md text-[11px] font-medium ${
                  trend === "up"
                    ? "bg-emerald-50 text-emerald-700"
                    : trend === "down"
                    ? "bg-rose-50 text-rose-700"
                    : "bg-slate-100 text-slate-600"
                }`}
              >
                {subValue}
              </span>
            </div>
          )}
        </>
      )}
    </div>
  );
}
