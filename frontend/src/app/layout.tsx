import type { Metadata } from "next";
import "./globals.css";
import { AppShell } from "@/components/AppShell";

export const metadata: Metadata = {
  title: "SmartBI — Enterprise Business Intelligence Assistant",
  description:
    "Integrated Business Intelligence Platform: Read-Only SQLite, Analytics, LSTM Forecasting, 1D-CNN Anomaly Detection, ChromaDB RAG, and Gemini Copilot.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body>
        <AppShell>{children}</AppShell>
      </body>
    </html>
  );
}
