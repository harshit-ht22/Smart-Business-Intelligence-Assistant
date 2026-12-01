/**
 * Shared formatting and browser CSV download utilities.
 */

export function fmtCurrency(val?: number | null): string {
  if (val == null || Number.isNaN(Number(val))) return "$0.00";
  const num = Number(val);
  const absFormatted = Math.abs(num).toLocaleString("en-US", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  });
  return num < 0 ? `-$${absFormatted}` : `$${absFormatted}`;
}

export function fmtCompactCurrency(val?: number | null): string {
  if (val == null || Number.isNaN(Number(val))) return "$0";
  const num = Number(val);
  if (Math.abs(num) >= 1_000_000) return `$${(num / 1_000_000).toFixed(2)}M`;
  if (Math.abs(num) >= 1_000) return `$${(num / 1_000).toFixed(1)}k`;
  return `$${num.toFixed(0)}`;
}

export function fmtPct(val?: number | null, digits = 2): string {
  if (val == null || Number.isNaN(Number(val))) return "0.00%";
  return `${Number(val).toFixed(digits)}%`;
}

export function exportToCsv(filename: string, rows: Array<Record<string, unknown>>): void {
  if (!rows || rows.length === 0) return;
  const headers = Object.keys(rows[0]);
  const escapeCell = (v: unknown) => {
    const s = String(v ?? "").replace(/"/g, '""');
    return /[",\n]/.test(s) ? `"${s}"` : s;
  };
  const csv = [
    headers.join(","),
    ...rows.map((r) => headers.map((h) => escapeCell(r[h])).join(",")),
  ].join("\n");

  const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  URL.revokeObjectURL(url);
}
