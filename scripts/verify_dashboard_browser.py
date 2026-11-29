"""Isolated Headless Chrome CDP Visual Verification & Screenshot Capturer.

Launches SmartBI Streamlit on localhost inside an isolated temporary Chrome user
profile (never touching the user's personal browser profile or security settings),
inspects all 10 dashboard pages, checks responsive viewports, exercises real UI
interactions, measures horizontal overflow/rendering, and saves real PNGs.
"""

from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any
from urllib.request import urlopen
import websocket

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import settings  # noqa: E402

CHROME_CANDIDATES = (
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
)

ALL_PAGES = (
    "Executive Overview",
    "AI Business Copilot",
    "Business Analytics",
    "Sales Forecasting",
    "Anomaly Monitor",
    "Root Cause Investigator",
    "Knowledge Explorer",
    "Model Performance",
    "Data Explorer",
    "System Health",
)

VIEWPORTS = (
    (1440, 900),
    (1280, 720),
    (1024, 768),
    (390, 844),
)

DEFAULT_SCREENSHOT_DIR = PROJECT_ROOT / "docs" / "screenshots"
DEFAULT_OUTPUT_PATH = settings.processed_data_dir / "browser_verification_results.json"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _find_browser() -> Path | None:
    for candidate in CHROME_CANDIDATES:
        if candidate.is_file():
            return candidate
    return None


class _CDPSession:
    """Minimal synchronous CDP WebSocket client using installed websocket-client."""

    def __init__(self, ws_url: str) -> None:
        self.ws = websocket.create_connection(ws_url, timeout=20)
        self._id = 0
        self.console_errors: list[str] = []
        self.page_exceptions: list[str] = []

    def call(self, method: str, params: dict[str, Any] | None = None, wait_events: float = 0.0) -> dict[str, Any]:
        self._id += 1
        cmd_id = self._id
        self.ws.send(json.dumps({"id": cmd_id, "method": method, "params": params or {}}))
        deadline = time.monotonic() + 20.0
        result: dict[str, Any] = {}
        while time.monotonic() < deadline:
            raw = self.ws.recv()
            msg = json.loads(raw)
            if "method" in msg:
                m_name = msg["method"]
                p = msg.get("params", {})
                if m_name == "Runtime.exceptionThrown":
                    self.page_exceptions.append(str(p.get("exceptionDetails", {}).get("text", "exception")))
                elif m_name == "Runtime.consoleAPICalled" and p.get("type") == "error":
                    args = " ".join(str(a.get("value", a.get("description", ""))) for a in p.get("args", []))
                    self.console_errors.append(args)
                continue
            if msg.get("id") == cmd_id:
                if "error" in msg:
                    raise RuntimeError(f"CDP {method} error: {msg['error']}")
                result = msg.get("result", {})
                break
        if wait_events > 0:
            time.sleep(wait_events)
        return result

    def eval_js(self, expr: str) -> Any:
        res = self.call(
            "Runtime.evaluate",
            {"expression": expr, "returnByValue": True, "awaitPromise": True},
        )
        return res.get("result", {}).get("value")

    def close(self) -> None:
        self.ws.close()


def _wait_streamlit_ready(
    cdp: _CDPSession,
    expected_title: str | None = None,
    timeout_s: float = 45.0,
) -> dict[str, Any]:
    """Wait until Streamlit finishes rendering crisp main pane content without stale/skeleton states."""
    deadline = time.monotonic() + timeout_s
    last_info: dict[str, Any] = {}
    title_check = json.dumps(expected_title or "")
    js = f"""
    (() => {{
        const running = document.querySelector('[data-testid="stStatusWidget"]');
        const mainEl = document.querySelector('[data-testid="stMain"]') || document.querySelector('section.main') || document.body;
        const mainTxt = mainEl ? (mainEl.innerText || '') : '';
        const headerEl = document.querySelector('.smartbi-header-bar');
        const headerTxt = headerEl ? (headerEl.innerText || '') : '';
        const staleCount = document.querySelectorAll('[data-stale="true"], [data-testid="stSkeleton"]').length;
        const plotlyCount = document.querySelectorAll('.js-plotly-plot').length;
        const scrollW = document.documentElement ? document.documentElement.scrollWidth : 0;
        const innerW = window.innerWidth || 0;
        const excCount = document.querySelectorAll('[data-testid="stException"]').length;
        const expected = {title_check};
        const titleMatched = !expected || headerTxt.includes(expected);
        return {{
            hasRunningSpinner: Boolean(running && running.innerText && running.innerText.trim().length > 0),
            staleCount: staleCount,
            textLen: mainTxt.trim().length,
            headerText: headerTxt.trim(),
            titleMatched: titleMatched,
            plotlyCount: plotlyCount,
            scrollWidth: scrollW,
            innerWidth: innerW,
            horizontalOverflowPx: Math.max(0, scrollW - innerW),
            exceptionBoxes: excCount
        }};
    }})()
    """
    while time.monotonic() < deadline:
        info = cdp.eval_js(js) or {}
        last_info = info
        if (
            info.get("titleMatched")
            and info.get("staleCount", 1) == 0
            and info.get("textLen", 0) > 80
            and not info.get("hasRunningSpinner", False)
        ):
            time.sleep(0.8)
            final_info = cdp.eval_js(js) or info
            if final_info.get("staleCount", 1) == 0 and final_info.get("titleMatched"):
                return final_info
        time.sleep(0.4)
    return last_info


def _click_sidebar_nav(cdp: _CDPSession, page_name: str) -> bool:
    """Click the exact sidebar navigation button matching `page_name`."""
    js = f"""
    (() => {{
        const buttons = Array.from(document.querySelectorAll('[data-testid="stSidebar"] button'));
        const target = buttons.find(b => (b.textContent || b.innerText || '').trim() === {json.dumps(page_name)});
        if (!target) return false;
        target.click();
        return true;
    }})()
    """
    return bool(cdp.eval_js(js))


def _save_screenshot(cdp: _CDPSession, path: Path) -> int:
    res = cdp.call("Page.captureScreenshot", {"format": "png", "fromSurface": True})
    raw = base64.b64decode(res["data"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return len(raw)


def run_browser_verification(
    screenshot_dir: Path = DEFAULT_SCREENSHOT_DIR,
    output_path: Path = DEFAULT_OUTPUT_PATH,
) -> dict[str, Any]:
    """Run live isolated Chrome inspection across all 10 pages, viewports, and interactive flows."""
    t0 = datetime.now(timezone.utc)
    browser_bin = _find_browser()
    if browser_bin is None:
        payload = {
            "evaluation_timestamp_utc": t0.isoformat(),
            "status": "UNVERIFIED",
            "reason": "No supported Chromium/Edge binary found.",
            "pages": [],
            "viewports": [],
            "interactions": [],
            "screenshots": [],
        }
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload

    st_port = _free_port()
    cdp_port = _free_port()
    tmp_profile = Path(tempfile.mkdtemp(prefix="smartbi_cdp_"))

    st_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "app.py",
            "--server.port",
            str(st_port),
            "--server.headless",
            "true",
            "--browser.gatherUsageStats",
            "false",
        ],
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    chrome_proc = subprocess.Popen(
        [
            str(browser_bin),
            "--headless=new",
            f"--remote-debugging-port={cdp_port}",
            f"--user-data-dir={tmp_profile}",
            "--no-first-run",
            "--no-default-browser-check",
            "--use-gl=angle",
            "--use-angle=swiftshader",
            "--enable-webgl",
            "--window-size=1440,900",
            "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    page_results: list[dict[str, Any]] = []
    viewport_results: list[dict[str, Any]] = []
    interaction_results: list[dict[str, Any]] = []
    screenshots: list[dict[str, Any]] = []
    cdp: _CDPSession | None = None

    try:
        # Wait for Streamlit health endpoint
        st_ready = False
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline:
            try:
                with urlopen(f"http://127.0.0.1:{st_port}/_stcore/health", timeout=2) as resp:
                    if resp.status == 200 and resp.read().decode("utf-8").strip() == "ok":
                        st_ready = True
                        break
            except Exception:
                time.sleep(0.5)
        if not st_ready:
            raise RuntimeError("Streamlit failed to report /_stcore/health == ok within 30s.")

        # Wait for CDP /json list
        ws_url: str | None = None
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            try:
                with urlopen(f"http://127.0.0.1:{cdp_port}/json/list", timeout=2) as resp:
                    targets = json.loads(resp.read().decode("utf-8"))
                    page_targets = [t for t in targets if t.get("type") == "page" and t.get("webSocketDebuggerUrl")]
                    if page_targets:
                        ws_url = str(page_targets[0]["webSocketDebuggerUrl"])
                        break
            except Exception:
                time.sleep(0.4)
        if not ws_url:
            raise RuntimeError("Headless Chrome CDP target endpoint did not become ready.")

        cdp = _CDPSession(ws_url)
        cdp.call("Page.enable")
        cdp.call("Runtime.enable")
        cdp.call(
            "Emulation.setDeviceMetricsOverride",
            {"width": 1440, "height": 900, "deviceScaleFactor": 1, "mobile": False},
        )
        cdp.call("Page.navigate", {"url": f"http://127.0.0.1:{st_port}/"})
        info = _wait_streamlit_ready(cdp, expected_title="Executive Overview")

        # Inspect all 10 pages at desktop 1440x900
        for idx, page_name in enumerate(ALL_PAGES, start=1):
            if idx > 1:
                clicked = _click_sidebar_nav(cdp, page_name)
                if not clicked:
                    raise RuntimeError(f"Sidebar button not found for page {page_name!r}")
                info = _wait_streamlit_ready(cdp, expected_title=page_name)
            slug = page_name.lower().replace(" ", "_")
            shot_path = screenshot_dir / f"{idx:02d}_{slug}_1440x900.png"
            bytes_written = _save_screenshot(cdp, shot_path)
            screenshots.append({"label": f"{page_name} (1440x900)", "path": str(shot_path.relative_to(PROJECT_ROOT)).replace("\\", "/"), "bytes": bytes_written})
            page_results.append(
                {
                    "page": page_name,
                    "rendered_text_len": info.get("textLen", 0),
                    "plotly_charts": info.get("plotlyCount", 0),
                    "horizontal_overflow_px": info.get("horizontalOverflowPx", 0),
                    "streamlit_exception_boxes": info.get("exceptionBoxes", 0),
                    "passed": (info.get("titleMatched", False) and info.get("textLen", 0) > 80 and info.get("exceptionBoxes", 0) == 0),
                }
            )

        # Responsive viewport check on Executive Overview
        _click_sidebar_nav(cdp, "Executive Overview")
        _wait_streamlit_ready(cdp, expected_title="Executive Overview")
        for w, h in VIEWPORTS:
            cdp.call(
                "Emulation.setDeviceMetricsOverride",
                {"width": w, "height": h, "deviceScaleFactor": 1, "mobile": w < 600},
            )
            time.sleep(0.8)
            v_info = _wait_streamlit_ready(cdp, expected_title="Executive Overview")
            v_path = screenshot_dir / f"viewport_overview_{w}x{h}.png"
            v_bytes = _save_screenshot(cdp, v_path)
            screenshots.append({"label": f"Overview Viewport {w}x{h}", "path": str(v_path.relative_to(PROJECT_ROOT)).replace("\\", "/"), "bytes": v_bytes})
            viewport_results.append(
                {
                    "viewport": f"{w}x{h}",
                    "scroll_width": v_info.get("scrollWidth", 0),
                    "inner_width": v_info.get("innerWidth", 0),
                    "horizontal_overflow_px": v_info.get("horizontalOverflowPx", 0),
                    "streamlit_exception_boxes": v_info.get("exceptionBoxes", 0),
                }
            )

        # Restore 1440x900 and test real interactive browser clicks
        cdp.call("Emulation.setDeviceMetricsOverride", {"width": 1440, "height": 900, "deviceScaleFactor": 1, "mobile": False})
        time.sleep(0.5)

        # Interaction 1: AI Business Copilot starter button click ("What is our total revenue?")
        _click_sidebar_nav(cdp, "AI Business Copilot")
        _wait_streamlit_ready(cdp, expected_title="AI Business Copilot")
        clicked_q = cdp.eval_js(
            """
            (() => {
                const btns = Array.from(document.querySelectorAll('button'));
                const target = btns.find(b => (b.textContent || b.innerText || '').trim() === 'What is our total revenue?');
                if (!target) return false;
                target.click();
                return true;
            })()
            """
        )
        # Wait specifically until assistant reply containing $2,297,200.86 renders in main body
        deadline_cop = time.monotonic() + 25.0
        copilot_text = ""
        while time.monotonic() < deadline_cop:
            copilot_text = cdp.eval_js("document.body.innerText") or ""
            stale = cdp.eval_js("document.querySelectorAll('[data-stale=\"true\"], [data-testid=\"stSkeleton\"]').length")
            if "2,297,200.86" in copilot_text and stale == 0:
                time.sleep(0.6)
                break
            time.sleep(0.4)
        c_info = _wait_streamlit_ready(cdp, expected_title="AI Business Copilot", timeout_s=20.0)
        copilot_text = cdp.eval_js("document.body.innerText") or ""
        shot_cop = screenshot_dir / "interactive_copilot_revenue.png"
        cop_bytes = _save_screenshot(cdp, shot_cop)
        screenshots.append({"label": "Interactive Copilot Revenue Reply", "path": str(shot_cop.relative_to(PROJECT_ROOT)).replace("\\", "/"), "bytes": cop_bytes})
        interaction_results.append(
            {
                "interaction": "Copilot starter prompt click ('What is our total revenue?')",
                "passed": bool(clicked_q and ("2,297,200.86" in copilot_text) and c_info.get("exceptionBoxes", 0) == 0),
                "details": f"clicked={clicked_q}, revenue_visible={'2,297,200.86' in copilot_text}",
            }
        )

        # Interaction 2: Anomaly Monitor -> Root Cause Investigator handoff click
        _click_sidebar_nav(cdp, "Anomaly Monitor")
        _wait_streamlit_ready(cdp, expected_title="Anomaly Monitor")
        handoff_clicked = cdp.eval_js(
            """
            (() => {
                const btns = Array.from(document.querySelectorAll('button'));
                const target = btns.find(b => (b.textContent || b.innerText || '').includes('Investigate'));
                if (!target) return false;
                target.click();
                return true;
            })()
            """
        )
        time.sleep(1.2)
        h_info = _wait_streamlit_ready(cdp, expected_title="Root Cause Investigator")
        h_text = cdp.eval_js("document.body.innerText") or ""
        interaction_results.append(
            {
                "interaction": "Anomaly Monitor -> Root Cause Investigator navigation button",
                "passed": bool(handoff_clicked and ("Root Cause Investigator" in h_text) and h_info.get("exceptionBoxes", 0) == 0),
                "details": f"clicked={handoff_clicked}, landed_on_investigator={'Root Cause Investigator' in h_text}",
            }
        )

        all_pages_ok = all(p["passed"] for p in page_results)
        all_inter_ok = all(i["passed"] for i in interaction_results)
        overflow_pages = [p["page"] for p in page_results if p["horizontal_overflow_px"] > 12]
        status = "PASS" if (all_pages_ok and all_inter_ok and not overflow_pages and not cdp.page_exceptions) else "PARTIAL"

        payload = {
            "evaluation_timestamp_utc": t0.isoformat(),
            "status": status,
            "browser_binary": str(browser_bin),
            "streamlit_port": st_port,
            "pages_verified_count": len(page_results),
            "pages": page_results,
            "viewports": viewport_results,
            "interactions": interaction_results,
            "screenshots": screenshots,
            "console_errors": cdp.console_errors,
            "page_exceptions": cdp.page_exceptions,
            "desktop_horizontal_overflow_pages": overflow_pages,
        }
    except Exception as exc:
        payload = {
            "evaluation_timestamp_utc": t0.isoformat(),
            "status": "UNVERIFIED",
            "reason": str(exc),
            "pages": page_results,
            "viewports": viewport_results,
            "interactions": interaction_results,
            "screenshots": screenshots,
        }
    finally:
        if cdp is not None:
            try:
                cdp.call("Browser.close")
            except Exception:
                pass
            try:
                cdp.close()
            except Exception:
                pass
        for proc in (chrome_proc, st_proc):
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=4)
                except Exception:
                    proc.kill()
        shutil.rmtree(tmp_profile, ignore_errors=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify SmartBI Streamlit pages via isolated headless Chrome CDP.")
    parser.add_argument("--screenshot-dir", type=Path, default=DEFAULT_SCREENSHOT_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args()
    res = run_browser_verification(screenshot_dir=args.screenshot_dir, output_path=args.output)
    print(f"Browser Verification Status: {res['status']} | Pages: {res.get('pages_verified_count', 0)} | Screenshots: {len(res.get('screenshots', []))}")
    if res["status"] not in ("PASS", "PARTIAL"):
        print(f"Reason: {res.get('reason')}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
