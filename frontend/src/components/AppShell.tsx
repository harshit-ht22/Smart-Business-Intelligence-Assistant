"use client";

import { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { Menu, Sparkles, Database } from "lucide-react";
import { NAV_GROUPS, Sidebar } from "./Sidebar";
import { api, isBackendUrlUnconfigured } from "@/lib/api";

export function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const [mobileOpen, setMobileOpen] = useState(false);
  const [apiStatus, setApiStatus] = useState<
    "checking" | "online" | "offline" | "unconfigured"
  >("checking");

  const checkHealth = useCallback(() => {
    if (isBackendUrlUnconfigured()) {
      setApiStatus("unconfigured");
      return;
    }
    setApiStatus("checking");
    api
      .getHealth()
      .then((res) => {
        setApiStatus(res.status === "ok" ? "online" : "offline");
      })
      .catch(() => {
        setApiStatus("offline");
      });
  }, []);

  useEffect(() => {
    checkHealth();
  }, [checkHealth]);

  useEffect(() => {
    if (apiStatus !== "offline") return;
    const timer = setInterval(checkHealth, 12000);
    return () => clearInterval(timer);
  }, [apiStatus, checkHealth]);

  const activeMeta = NAV_GROUPS.flatMap((g) =>
    g.items.map((item) => ({ ...item, group: g.title }))
  ).find((i) => i.href === pathname) || {
    label: "Workspace",
    group: "SmartBI",
  };

  return (
    <div className="min-h-screen bg-slate-50 flex">
      <Sidebar mobileOpen={mobileOpen} onCloseMobile={() => setMobileOpen(false)} />

      <div className="flex-1 flex flex-col min-w-0 min-h-screen">
        {/* Enterprise Sticky Top Bar */}
        <header className="h-16 bg-white/95 backdrop-blur border-b border-slate-200 flex items-center justify-between px-4 sm:px-6 lg:px-8 sticky top-0 z-20">
          <div className="flex items-center gap-3 min-w-0">
            <button
              onClick={() => setMobileOpen(true)}
              className="lg:hidden p-2 -ml-1 rounded-lg text-slate-600 hover:bg-slate-100"
              aria-label="Open navigation menu"
            >
              <Menu className="w-5 h-5" />
            </button>
            <div className="min-w-0">
              <div className="flex items-center gap-1.5 text-[11px] font-medium text-slate-400">
                <span className="hidden sm:inline">{activeMeta.group}</span>
                <span className="hidden sm:inline">/</span>
                <span className="text-slate-700 font-semibold truncate">{activeMeta.label}</span>
              </div>
              <p className="text-[11px] text-slate-400 hidden md:block">
                Retail Analytics, Forecasting &amp; Root Cause Platform
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2 sm:gap-3 shrink-0">
            {/* Dataset Badge */}
            <Link
              href="/data"
              className="hidden md:inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-[11px] font-medium bg-slate-100 text-slate-700 hover:bg-slate-200/70 transition-colors"
            >
              <Database className="w-3.5 h-3.5 text-slate-500" />
              <span>SQLite · 9,994 rows</span>
            </Link>

            {/* Backend Connection Indicator */}
            <button
              type="button"
              onClick={checkHealth}
              className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[11px] font-semibold border transition-colors ${
                apiStatus === "online"
                  ? "bg-emerald-50 text-emerald-700 border-emerald-200"
                  : apiStatus === "checking"
                  ? "bg-amber-50 text-amber-700 border-amber-200"
                  : "bg-rose-50 text-rose-700 border-rose-200 hover:bg-rose-100/70"
              }`}
              title="Click to re-check backend connection"
            >
              <span
                className={`w-1.5 h-1.5 rounded-full ${
                  apiStatus === "online"
                    ? "bg-emerald-500"
                    : apiStatus === "checking"
                    ? "bg-amber-500 animate-pulse"
                    : "bg-rose-500"
                }`}
              />
              <span>
                {apiStatus === "online"
                  ? "API Online"
                  : apiStatus === "checking"
                  ? "Waking API..."
                  : apiStatus === "unconfigured"
                  ? "Set Backend URL"
                  : "Backend Asleep"}
              </span>
            </button>

            {/* Ask Copilot Quick Action */}
            {pathname !== "/copilot" && (
              <Link href="/copilot" className="btn-primary py-1.5 px-3">
                <Sparkles className="w-3.5 h-3.5" />
                <span className="hidden sm:inline">Ask Copilot</span>
                <span className="sm:hidden">Copilot</span>
              </Link>
            )}
          </div>
        </header>

        {/* Workspace Container */}
        <main className="flex-1 p-4 sm:p-6 lg:p-8 max-w-7xl w-full mx-auto">
          {children}
        </main>
      </div>
    </div>
  );
}
