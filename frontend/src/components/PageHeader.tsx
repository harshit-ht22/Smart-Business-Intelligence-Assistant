import type { ReactNode } from "react";

interface PageHeaderProps {
  title: string;
  subtitle: string;
  badge?: string;
  badgeTone?: "blue" | "emerald" | "amber" | "slate";
  actions?: ReactNode;
}

const TONE_MAP = {
  blue: "bg-blue-50 text-blue-700 border-blue-200",
  emerald: "bg-emerald-50 text-emerald-700 border-emerald-200",
  amber: "bg-amber-50 text-amber-800 border-amber-200",
  slate: "bg-slate-100 text-slate-700 border-slate-200",
};

export function PageHeader({
  title,
  subtitle,
  badge,
  badgeTone = "slate",
  actions,
}: PageHeaderProps) {
  return (
    <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4 pb-4 border-b border-slate-200/80">
      <div>
        <div className="flex flex-wrap items-center gap-2.5">
          <h1 className="text-xl sm:text-2xl font-bold text-slate-900 tracking-tight">{title}</h1>
          {badge && (
            <span
              className={`inline-flex items-center px-2 py-0.5 rounded-full text-[11px] font-semibold border ${TONE_MAP[badgeTone]}`}
            >
              {badge}
            </span>
          )}
        </div>
        <p className="text-xs sm:text-sm text-slate-500 mt-1">{subtitle}</p>
      </div>
      {actions && <div className="flex flex-wrap items-center gap-2 shrink-0">{actions}</div>}
    </div>
  );
}
