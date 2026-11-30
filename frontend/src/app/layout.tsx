import type { Metadata } from "next";
import "./globals.css";
import { Sidebar } from "@/components/Sidebar";

export const metadata: Metadata = {
  title: "SmartBI — Smart Business Intelligence Assistant",
  description:
    "Integrated Business Intelligence Assistant: SQLite, Analytics, LSTM Forecasting, 1D-CNN Anomaly Detection, RAG, and Gemini Copilot.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="min-h-screen bg-slate-50 flex">
        <Sidebar />
        <main className="flex-1 flex flex-col min-w-0 overflow-y-auto min-h-screen">
          <header className="h-16 bg-white border-b border-slate-200 flex items-center justify-between px-8 sticky top-0 z-10">
            <div>
              <h2 className="font-semibold text-slate-800 text-sm">Sample Superstore Intelligence</h2>
              <p className="text-xs text-slate-400">Database for Data Science · Final Project</p>
            </div>
            <div className="flex items-center gap-3">
              <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-medium bg-emerald-50 text-emerald-700 border border-emerald-200">
                <span className="w-1.5 h-1.5 rounded-full bg-emerald-500"></span>
                System Online
              </span>
            </div>
          </header>
          <div className="flex-1 p-8 max-w-7xl w-full mx-auto">{children}</div>
        </main>
      </body>
    </html>
  );
}
