interface KPICardProps {
  label: string;
  value: string | number;
  subValue?: string;
  trend?: "up" | "down" | "neutral";
}

export function KPICard({ label, value, subValue, trend }: KPICardProps) {
  return (
    <div className="p-4 bg-white border border-slate-200 rounded-lg shadow-sm">
      <p className="text-xs font-medium text-slate-500 uppercase tracking-wide">{label}</p>
      <p className="text-2xl font-bold text-slate-900 mt-1">{value}</p>
      {subValue && (
        <p
          className={`text-xs mt-1.5 font-medium ${
            trend === "up"
              ? "text-emerald-600"
              : trend === "down"
              ? "text-rose-600"
              : "text-slate-500"
          }`}
        >
          {subValue}
        </p>
      )}
    </div>
  );
}
