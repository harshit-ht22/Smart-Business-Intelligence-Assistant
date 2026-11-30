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
} from "lucide-react";

const NAV_ITEMS = [
  { href: "/", label: "Executive Overview", icon: LayoutDashboard },
  { href: "/copilot", label: "AI Copilot", icon: Bot },
  { href: "/analytics", label: "Business Analytics", icon: BarChart3 },
  { href: "/forecasting", label: "Sales Forecasting", icon: TrendingUp },
  { href: "/anomalies", label: "Anomaly Monitor", icon: AlertTriangle },
  { href: "/investigator", label: "Root Cause Investigator", icon: SearchCode },
  { href: "/knowledge", label: "Knowledge Explorer", icon: BookOpen },
  { href: "/evaluation", label: "Model Benchmarks", icon: Award },
  { href: "/data", label: "Data & SQL Explorer", icon: Database },
  { href: "/health", label: "System Health", icon: Activity },
  { href: "/about", label: "About & Submission", icon: GraduationCap },
];

export function Sidebar() {
  const pathname = usePathname();

  return (
    <aside className="w-64 bg-white border-r border-slate-200 flex flex-col shrink-0 min-h-screen">
      {/* Brand Header */}
      <div className="h-16 flex items-center px-6 border-b border-slate-100 gap-3">
        <div className="w-8 h-8 rounded-lg bg-blue-600 flex items-center justify-center text-white font-bold text-sm shadow-sm">
          BI
        </div>
        <div>
          <h1 className="font-semibold text-slate-900 text-sm leading-tight">SmartBI</h1>
          <p className="text-xs text-slate-500 font-normal">Business Assistant</p>
        </div>
      </div>

      {/* Navigation */}
      <nav className="flex-1 px-3 py-4 space-y-1 overflow-y-auto">
        <div className="px-3 pb-2 text-[10px] font-semibold tracking-wider text-slate-400 uppercase">
          Analytics & AI
        </div>
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          const isActive = pathname === item.href;
          return (
            <Link
              key={item.href}
              href={item.href}
              className={`flex items-center gap-3 px-3 py-2 rounded-md text-sm font-medium transition-colors ${
                isActive
                  ? "bg-blue-50 text-blue-700 font-semibold"
                  : "text-slate-600 hover:bg-slate-50 hover:text-slate-900"
              }`}
            >
              <Icon className={`w-4 h-4 shrink-0 ${isActive ? "text-blue-600" : "text-slate-400"}`} />
              <span className="truncate">{item.label}</span>
            </Link>
          );
        })}
      </nav>

      {/* Footer Info */}
      <div className="p-4 border-t border-slate-100 text-xs text-slate-500 bg-slate-50/50">
        <div className="flex items-center gap-2">
          <span className="w-2 h-2 rounded-full bg-emerald-500"></span>
          <span className="font-medium text-slate-700">Academic Prototype</span>
        </div>
        <p className="mt-1 text-[11px] text-slate-400">Database for Data Science</p>
      </div>
    </aside>
  );
}
