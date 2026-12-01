"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import {
  LayoutDashboard,
  Bot,
  BarChart3,
  TrendingUp,
  AlertTriangle,
  SearchCode,
  BookOpen,
  Award,
  Database,
  Activity,
  GraduationCap,
  X,
  ShieldCheck,
} from "lucide-react";

export const NAV_GROUPS = [
  {
    title: "Intelligence Workspace",
    items: [
      { href: "/", label: "Executive Overview", icon: LayoutDashboard },
      { href: "/copilot", label: "AI Copilot", icon: Bot },
      { href: "/analytics", label: "Business Analytics", icon: BarChart3 },
    ],
  },
  {
    title: "ML & Root Cause",
    items: [
      { href: "/forecasting", label: "Sales Forecasting", icon: TrendingUp },
      { href: "/anomalies", label: "Anomaly Monitor", icon: AlertTriangle },
      { href: "/investigator", label: "Root Cause Investigator", icon: SearchCode },
    ],
  },
  {
    title: "Data & Governance",
    items: [
      { href: "/knowledge", label: "Knowledge Explorer", icon: BookOpen },
      { href: "/data", label: "Data & SQL Explorer", icon: Database },
      { href: "/evaluation", label: "Model Benchmarks", icon: Award },
      { href: "/health", label: "System Health", icon: Activity },
      { href: "/about", label: "About & Submission", icon: GraduationCap },
    ],
  },
];

interface SidebarProps {
  mobileOpen?: boolean;
  onCloseMobile?: () => void;
}

export function Sidebar({ mobileOpen = false, onCloseMobile }: SidebarProps) {
  const pathname = usePathname();

  const navContent = (
    <div className="flex flex-col h-full bg-white border-r border-slate-200">
      {/* Brand Header */}
      <div className="h-16 flex items-center justify-between px-5 border-b border-slate-100 shrink-0">
        <Link href="/" className="flex items-center gap-3 group" onClick={onCloseMobile}>
          <div className="w-9 h-9 rounded-xl bg-slate-900 group-hover:bg-blue-600 transition-colors flex items-center justify-center text-white font-bold text-xs tracking-tight shadow-sm">
            SB
          </div>
          <div>
            <div className="flex items-center gap-1.5">
              <span className="font-bold text-slate-900 text-sm tracking-tight">SmartBI</span>
              <span className="text-[10px] font-semibold px-1.5 py-0.5 rounded bg-blue-50 text-blue-700 border border-blue-100">
                v1.0
              </span>
            </div>
            <p className="text-[11px] text-slate-500 leading-tight">Enterprise BI Copilot</p>
          </div>
        </Link>
        {onCloseMobile && (
          <button
            onClick={onCloseMobile}
            className="lg:hidden p-1.5 rounded-lg text-slate-400 hover:text-slate-700 hover:bg-slate-100"
            aria-label="Close navigation menu"
          >
            <X className="w-4 h-4" />
          </button>
        )}
      </div>

      {/* Navigation Groups */}
      <nav className="flex-1 px-3 py-4 space-y-5 overflow-y-auto">
        {NAV_GROUPS.map((group) => (
          <div key={group.title}>
            <div className="px-3 pb-1.5 text-[10px] font-semibold tracking-wider text-slate-400 uppercase">
              {group.title}
            </div>
            <div className="space-y-0.5">
              {group.items.map((item) => {
                const Icon = item.icon;
                const isActive = pathname === item.href;
                return (
                  <Link
                    key={item.href}
                    href={item.href}
                    onClick={onCloseMobile}
                    className={`flex items-center gap-2.5 px-3 py-2 rounded-lg text-[13px] transition-all ${
                      isActive
                        ? "bg-slate-900 text-white font-semibold shadow-sm"
                        : "text-slate-600 hover:bg-slate-100/80 hover:text-slate-900 font-medium"
                    }`}
                  >
                    <Icon
                      className={`w-4 h-4 shrink-0 ${
                        isActive ? "text-blue-400" : "text-slate-400"
                      }`}
                    />
                    <span className="truncate">{item.label}</span>
                  </Link>
                );
              })}
            </div>
          </div>
        ))}
      </nav>

      {/* Footer Info */}
      <div className="p-3.5 m-3 rounded-xl bg-slate-50 border border-slate-200/80 text-xs shrink-0">
        <div className="flex items-center gap-2 text-slate-800 font-semibold">
          <ShieldCheck className="w-4 h-4 text-emerald-600 shrink-0" />
          <span className="truncate">Read-Only Guarded</span>
        </div>
        <p className="mt-1 text-[11px] text-slate-500 leading-snug">
          SQLite `?mode=ro` · AST Validator · Evidence Checked
        </p>
      </div>
    </div>
  );

  return (
    <>
      {/* Desktop Sticky Sidebar */}
      <aside className="hidden lg:block w-64 shrink-0 sticky top-0 h-screen">
        {navContent}
      </aside>

      {/* Mobile Drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 lg:hidden flex">
          <div
            className="fixed inset-0 bg-slate-900/40 backdrop-blur-[1px]"
            onClick={onCloseMobile}
          />
          <div className="relative w-64 max-w-[80vw] h-full shadow-xl">{navContent}</div>
        </div>
      )}
    </>
  );
}
