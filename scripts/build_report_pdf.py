"""Convert docs/FINAL_PROJECT_REPORT.md into a formatted A4 academic PDF via Headless Chrome."""

from __future__ import annotations

import argparse
from html import escape
from pathlib import Path
import re
import subprocess
import tempfile

from markdown_it import MarkdownIt


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_MD = PROJECT_ROOT / "docs" / "FINAL_PROJECT_REPORT.md"
DEFAULT_OUTPUT_PDF = PROJECT_ROOT / "docs" / "submission" / "SmartBI_Final_Project_Report.pdf"
CHROME_EXE = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")

CSS_STYLES = """
@page {
    size: A4 portrait;
    margin: 22mm 20mm 22mm 25mm;
    @top-right {
        content: "Smart Business Intelligence Assistant (SmartBI)";
        font-family: "Times New Roman", Times, serif;
        font-size: 9pt;
        color: #475569;
    }
    @bottom-left {
        content: "B.Tech CSE Project Report | Roll No. 2415001883";
        font-family: "Times New Roman", Times, serif;
        font-size: 9pt;
        color: #475569;
    }
    @bottom-right {
        content: "Page " counter(page) " of " counter(pages);
        font-family: "Times New Roman", Times, serif;
        font-size: 9pt;
        color: #1e293b;
    }
}
@page :first {
    @top-right { content: normal; }
    @bottom-left { content: normal; }
    @bottom-right { content: normal; }
}
body {
    font-family: "Times New Roman", Times, Georgia, serif;
    font-size: 12pt;
    line-height: 1.5;
    color: #0f172a;
    margin: 0;
    padding: 0;
    text-align: justify;
}
h1 {
    font-size: 20pt;
    line-height: 1.3;
    color: #1e3a5f;
    text-align: center;
    margin-top: 32pt;
    margin-bottom: 20pt;
    border-bottom: 2px solid #1e3a5f;
    padding-bottom: 12pt;
}
h2 {
    font-size: 15pt;
    line-height: 1.3;
    color: #1e3a5f;
    margin-top: 16pt;
    margin-bottom: 8pt;
    border-bottom: 1px solid #cbd5e1;
    padding-bottom: 4pt;
    page-break-after: avoid;
}
h2.chapter-break {
    page-break-before: always;
}
h3 {
    font-size: 13pt;
    color: #0f4c5c;
    margin-top: 12pt;
    margin-bottom: 5pt;
    page-break-after: avoid;
}
p {
    margin-top: 0;
    margin-bottom: 7pt;
}
ul, ol {
    margin-top: 3pt;
    margin-bottom: 8pt;
    padding-left: 20pt;
}
li {
    margin-bottom: 3pt;
}
table {
    width: 100%;
    border-collapse: collapse;
    margin: 10pt 0 12pt 0;
    font-size: 9.6pt;
    line-height: 1.35;
}
thead {
    display: table-header-group;
}
tr {
    page-break-inside: avoid;
}
th, td {
    border: 1px solid #94a3b8;
    padding: 4.5pt 6pt;
    text-align: left;
    vertical-align: top;
}
th {
    background-color: #eef4fa;
    color: #1e3a5f;
    font-weight: bold;
}
tr:nth-child(even) td {
    background-color: #f8fafc;
}
blockquote {
    border-left: 3px solid #1e3a5f;
    background-color: #f8fafc;
    margin: 8pt 0;
    padding: 8pt 12pt;
    font-style: normal;
}
code {
    font-family: Consolas, "Courier New", monospace;
    font-size: 9.2pt;
    background-color: #f1f5f9;
    padding: 1pt 3pt;
    border-radius: 2pt;
}
pre {
    background-color: #f8fafc;
    border: 1px solid #cbd5e1;
    padding: 8pt 10pt;
    font-size: 8.6pt;
    line-height: 1.35;
    overflow-x: auto;
    page-break-inside: avoid;
}
pre code {
    background: none;
    padding: 0;
}
figure {
    text-align: center;
    margin: 10pt auto 12pt auto;
    page-break-inside: avoid;
}
img {
    max-width: 96%;
    max-height: 290pt;
    width: auto;
    height: auto;
    border: 1px solid #cbd5e1;
    border-radius: 4pt;
    padding: 3pt;
    background: #ffffff;
}
figcaption {
    font-size: 9.5pt;
    color: #334155;
    font-style: italic;
    margin-top: 4pt;
    text-align: center;
}
.math-block {
    font-family: "Cambria Math", "Times New Roman", serif;
    background: #f8fafc;
    border-left: 2.5px solid #0f766e;
    padding: 7pt 10pt;
    margin: 8pt 0;
    text-align: center;
    font-size: 11pt;
    page-break-inside: avoid;
}
.math-inline {
    font-family: "Cambria Math", "Times New Roman", serif;
    font-style: italic;
}
hr {
    border: none;
    border-top: 1px solid #cbd5e1;
    margin: 12pt 0;
}
"""


def _read_braced_arg(s: str, pos: int) -> tuple[str, int] | None:
    """Read a balanced {...} group starting at pos; returns (inner, end_pos)."""
    if pos >= len(s) or s[pos] != "{":
        return None
    depth = 0
    start = pos + 1
    i = pos
    while i < len(s):
        ch = s[i]
        if ch == "\\" and i + 1 < len(s):
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return s[start:i], i + 1
        i += 1
    return None


def _replace_balanced_cmd(s: str, cmd: str, num_args: int, formatter) -> str:
    token = "\\" + cmd
    out: list[str] = []
    i = 0
    while i < len(s):
        idx = s.find(token, i)
        if idx == -1:
            out.append(s[i:])
            break
        # Ensure full command boundary
        after_cmd = idx + len(token)
        if after_cmd < len(s) and s[after_cmd].isalpha():
            out.append(s[i : after_cmd])
            i = after_cmd
            continue
        out.append(s[i:idx])
        cur = after_cmd
        args: list[str] = []
        ok = True
        for _ in range(num_args):
            while cur < len(s) and s[cur] == " ":
                cur += 1
            parsed = _read_braced_arg(s, cur)
            if parsed is None:
                ok = False
                break
            inner, cur = parsed
            args.append(inner)
        if ok:
            out.append(formatter(*args))
            i = cur
        else:
            out.append(token)
            i = after_cmd
    return "".join(out)


def _tex_to_readable_html(expr: str) -> str:
    """Convert TeX formulas recursively into clean offline HTML math typography."""
    text = expr.strip()
    text = text.replace(r"\{", "&#123;").replace(r"\}", "&#125;")
    text = text.replace(r"\left(", "(").replace(r"\right)", ")")
    text = text.replace(r"\left|", "|").replace(r"\right|", "|")
    text = text.replace(r"\left", "").replace(r"\right", "")
    text = _replace_balanced_cmd(text, "text", 1, lambda a: a)
    text = _replace_balanced_cmd(text, "mathbf", 1, lambda a: f"<b>{a}</b>")
    text = _replace_balanced_cmd(text, "mathcal", 1, lambda a: f"<i>{a}</i>")
    text = _replace_balanced_cmd(text, "mathbb", 1, lambda a: "ℝ" if a == "R" else a)
    text = _replace_balanced_cmd(text, "hat", 1, lambda a: f"{a}&#770;")
    text = _replace_balanced_cmd(text, "tilde", 1, lambda a: f"{a}&#771;")
    for _ in range(3):
        text = _replace_balanced_cmd(text, "frac", 2, lambda a, b: f"[{_tex_to_readable_html(a)}] / [{_tex_to_readable_html(b)}]")
        text = _replace_balanced_cmd(text, "sqrt", 1, lambda a: f"√({_tex_to_readable_html(a)})")

    replacements = [
        (r"\times", "×"),
        (r"\cdot", "·"),
        (r"\odot", "⊙"),
        (r"\top", "ᵀ"),
        (r"\le", "≤"),
        (r"\ge", "≥"),
        (r"\neq", "≠"),
        (r"\in", "∈"),
        (r"\to", "→"),
        (r"\sum", "∑"),
        (r"\sigma", "σ"),
        (r"\tanh", "tanh"),
        (r"\max", "max"),
        (r"\Delta", "Δ"),
        (r"\tau", "τ"),
        (r"\epsilon", "ε"),
        (r"\dots", "…"),
        (r"\%", "%"),
        (r"\quad", "&nbsp;&nbsp;&nbsp;"),
        (r"\|", "‖"),
    ]
    for src, dst in replacements:
        text = text.replace(src, dst)

    text = re.sub(r"_\{([^}]*)\}", r"<sub>\1</sub>", text)
    text = re.sub(r"\^\{([^}]*)\}", r"<sup>\1</sup>", text)
    text = re.sub(r"_([A-Za-z0-9]+)", r"<sub>\1</sub>", text)
    text = re.sub(r"\^([A-Za-z0-9ᵀ]+)", r"<sup>\1</sup>", text)
    return text


def _preprocess_markdown(md_text: str) -> str:
    """Replace display & genuine inline TeX blocks safely without touching `$123` currency inside backticks."""
    def _block_repl(match: re.Match[str]) -> str:
        return f'\n<div class="math-block">{_tex_to_readable_html(match.group(1))}</div>\n'

    processed = re.sub(r"\$\$(.*?)\$\$", _block_repl, md_text, flags=re.DOTALL)

    # Protect inline code spans first so `$...$` inside backticks is never misread as LaTeX
    code_stash: list[str] = []

    def _stash_code(match: re.Match[str]) -> str:
        code_stash.append(match.group(0))
        return f"@@CODESPAN_{len(code_stash) - 1}@@"

    processed = re.sub(r"`[^`\n]+`", _stash_code, processed)

    def _inline_repl(match: re.Match[str]) -> str:
        inner = match.group(1)
        if re.search(r"[\\_{}^=]", inner):
            return f'<span class="math-inline">{_tex_to_readable_html(inner)}</span>'
        return match.group(0)

    processed = re.sub(r"(?<!\\)\$(?!\d)([^\$\n]{1,120}?)(?<!\\)\$", _inline_repl, processed)
    for idx, original in enumerate(code_stash):
        processed = processed.replace(f"@@CODESPAN_{idx}@@", original)
    return processed


def _resolve_image_uri(raw_src: str, md_dir: Path) -> str:
    if raw_src.startswith(("http://", "https://", "file:///")):
        return raw_src
    target = (md_dir / raw_src.replace("%20", " ")).resolve()
    return target.as_uri()


def _wrap_figures_and_chapters(html_body: str, md_dir: Path) -> str:
    def _img_src(match: re.Match[str]) -> str:
        prefix, src, suffix = match.groups()
        return f'{prefix}{escape(_resolve_image_uri(src, md_dir), quote=True)}{suffix}'

    html_body = re.sub(r'(<img[^>]*src=")([^"]+)("[^>]*>)', _img_src, html_body)
    html_body = re.sub(
        r"<p>(<img[^>]+>)\s*(?:<br\s*/?>\s*)?<em>(.*?)</em></p>",
        r"<figure>\1<figcaption>\2</figcaption></figure>",
        html_body,
        flags=re.DOTALL,
    )
    html_body = re.sub(
        r"<h2>((?:Chapter \d+|References|Appendices)[^<]*)</h2>",
        r'<h2 class="chapter-break">\1</h2>',
        html_body,
    )
    html_body = re.sub(
        r"<h3>((?:Certificate|Declaration|Acknowledgement|Abstract|Table of Contents|List of Figures)[^<]*)</h3>",
        r'<h3 style="page-break-before: always;">\1</h3>',
        html_body,
    )
    return html_body


def count_pdf_pages(pdf_path: Path) -> int:
    raw = pdf_path.read_bytes()
    return len(re.findall(rb"/Type\s*/Page\b(?!s)", raw))


def build_pdf(
    input_md: Path = DEFAULT_INPUT_MD,
    output_pdf: Path = DEFAULT_OUTPUT_PDF,
    chrome_exe: Path = CHROME_EXE,
) -> tuple[Path, int, int]:
    """Compile Markdown report -> styled A4 HTML -> Headless Chrome PDF."""
    if not input_md.is_file():
        raise FileNotFoundError(f"Report source not found: {input_md}")
    if not chrome_exe.is_file():
        raise FileNotFoundError(f"Chrome executable not found: {chrome_exe}")

    raw_md = input_md.read_text(encoding="utf-8")
    clean_md = _preprocess_markdown(raw_md)
    md_parser = MarkdownIt("commonmark", {"html": True, "typographer": True}).enable("table")
    body_html = _wrap_figures_and_chapters(md_parser.render(clean_md), input_md.parent)

    full_html = (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '  <meta charset="utf-8">\n'
        "  <title>SmartBI Final Project Report</title>\n"
        f"  <style>{CSS_STYLES}</style>\n"
        "</head>\n"
        f"<body>\n{body_html}\n</body>\n"
        "</html>\n"
    )

    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="smartbi_pdf_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        html_file = tmp_path / "report.html"
        html_file.write_text(full_html, encoding="utf-8")
        user_data = tmp_path / "chrome_profile"
        cmd = [
            str(chrome_exe),
            "--headless=new",
            "--disable-gpu",
            f"--user-data-dir={user_data}",
            "--no-first-run",
            "--allow-file-access-from-files",
            "--no-pdf-header-footer",
            f"--print-to-pdf={output_pdf}",
            html_file.as_uri(),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if proc.returncode != 0 or not output_pdf.is_file():
            raise RuntimeError(f"Chrome PDF build failed ({proc.returncode}): {proc.stderr}")

    return output_pdf, count_pdf_pages(output_pdf), output_pdf.stat().st_size


def main() -> int:
    parser = argparse.ArgumentParser(description="Render FINAL_PROJECT_REPORT.md to A4 PDF.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_MD)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PDF)
    args = parser.parse_args()
    out, pages, size_bytes = build_pdf(input_md=args.input, output_pdf=args.output)
    print(f"Generated PDF: {out} | Pages: {pages} | Size: {size_bytes:,} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
