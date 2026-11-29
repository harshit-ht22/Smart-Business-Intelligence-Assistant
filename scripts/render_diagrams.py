"""Render offline publication-grade SVG and PNG diagrams for SmartBI documentation and Final Project Report."""

from __future__ import annotations

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / "docs" / "diagrams" / "exported"

PALETTE = {
    "bg": "#FFFFFF",
    "navy": "#1E3A5F",
    "blue_fill": "#EEF4FA",
    "teal": "#0F766E",
    "teal_fill": "#ECFEFF",
    "amber": "#B45309",
    "amber_fill": "#FFFBEB",
    "purple": "#5B21B6",
    "purple_fill": "#F5F3FF",
    "green": "#166534",
    "green_fill": "#F0FDF4",
    "red": "#991B1B",
    "red_fill": "#FEF2F2",
    "slate": "#334155",
    "slate_fill": "#F8FAFC",
    "text": "#0F172A",
    "muted": "#475569",
}


def _new_fig(width: float = 12.0, height: float = 7.0, title: str = ""):
    fig, ax = plt.subplots(figsize=(width, height), dpi=200)
    fig.patch.set_facecolor(PALETTE["bg"])
    ax.set_facecolor(PALETTE["bg"])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    if title:
        ax.text(
            50,
            96.5,
            title,
            ha="center",
            va="top",
            fontsize=13,
            fontweight="bold",
            color=PALETTE["navy"],
            family="DejaVu Sans",
        )
    return fig, ax


def _box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    edge: str = PALETTE["navy"],
    fill: str = PALETTE["blue_fill"],
    fontsize: float = 8.5,
    bold_first: bool = True,
):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.6,rounding_size=1.2",
        linewidth=1.4,
        edgecolor=edge,
        facecolor=fill,
    )
    ax.add_patch(patch)
    lines = text.split("\n")
    if bold_first and len(lines) > 1:
        ax.text(
            x + w / 2,
            y + h * 0.64,
            lines[0],
            ha="center",
            va="center",
            fontsize=fontsize,
            fontweight="bold",
            color=PALETTE["text"],
            family="DejaVu Sans",
            parse_math=False,
        )
        ax.text(
            x + w / 2,
            y + h * 0.30,
            "\n".join(lines[1:]),
            ha="center",
            va="center",
            fontsize=fontsize - 1.0,
            color=PALETTE["muted"],
            family="DejaVu Sans",
            parse_math=False,
        )
    else:
        ax.text(
            x + w / 2,
            y + h / 2,
            text,
            ha="center",
            va="center",
            fontsize=fontsize,
            fontweight="bold" if bold_first else "normal",
            color=PALETTE["text"],
            family="DejaVu Sans",
            parse_math=False,
        )


def _arrow(ax, x1: float, y1: float, x2: float, y2: float, label: str = "", color: str = "#475569", style: str = "->"):
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle=style,
        mutation_scale=12,
        linewidth=1.3,
        color=color,
    )
    ax.add_patch(arr)
    if label:
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(
            mx,
            my + 1.8,
            label,
            ha="center",
            va="center",
            fontsize=7.3,
            color=color,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85),
            parse_math=False,
        )


def _save(fig, name: str):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png_path = OUT_DIR / f"{name}.png"
    svg_path = OUT_DIR / f"{name}.svg"
    fig.savefig(png_path, bbox_inches="tight", dpi=220, facecolor=PALETTE["bg"])
    fig.savefig(svg_path, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close(fig)
    return png_path, svg_path


def render_01_high_level_architecture():
    fig, ax = _new_fig(13, 7.6, "SmartBI High-Level Multi-Layer System Architecture")
    _box(ax, 3, 74, 21, 13, "Business User\nStreamlit Web Browser UI\n(10 Interactive Views)", PALETTE["navy"], PALETTE["blue_fill"])
    _box(ax, 29, 74, 23, 13, "Presentation & State Layer\napp.py + app/views/ + app/state.py\n@st.cache_data & Service Registry", PALETTE["navy"], PALETTE["blue_fill"])
    _box(ax, 58, 74, 38, 13, "BusinessAssistantService (Orchestrator)\nScopeValidator -> IntentClassifier -> ServiceRouter\nGrounded Prompt + ResponseValidator", PALETTE["purple"], PALETTE["purple_fill"])

    _arrow(ax, 24.5, 80.5, 28.5, 80.5)
    _arrow(ax, 52.5, 80.5, 57.5, 80.5)

    # 6 Core Services Row
    svcs = [
        (3, "TextToSQL\nGemini + Schema"),
        (19, "Analytics\nKPIs, Trends, Margin"),
        (35, "Forecasting\nSeasonal Naive & LSTM"),
        (51, "Anomaly Detection\n1D-CNN + Z-Score"),
        (67, "Root Cause Inv.\nDrill-Down + Bennet"),
        (83, "RAG Retrieval\nall-MiniLM + Chroma"),
    ]
    for sx, stext in svcs:
        _box(ax, sx, 49, 14, 15, stext, PALETTE["teal"], PALETTE["teal_fill"], fontsize=8.0)
        _arrow(ax, 76, 73.5, sx + 7, 64.8)

    # Security + Persistence Row
    _box(ax, 3, 27, 25, 13, "SQLSafetyValidator\nsqlglot AST + Allowlist\nSingle SELECT / WITH Only", PALETTE["red"], PALETTE["red_fill"])
    _box(ax, 32, 27, 30, 13, "DatabaseService (Read-Only)\n?mode=ro + PRAGMA query_only\nset_authorizer + 500-row Limit", PALETTE["green"], PALETTE["green_fill"])
    _box(ax, 66, 27, 31, 13, "Vector & Model Stores\nrag/chroma_db (36 Docs / 62 Chunks)\nmodels/ (.keras LSTM & CNN)", PALETTE["amber"], PALETTE["amber_fill"])

    _arrow(ax, 10, 48.5, 13, 40.8)
    _arrow(ax, 28.5, 33.5, 31.5, 33.5)
    _arrow(ax, 26, 48.5, 42, 40.8)
    _arrow(ax, 42, 48.5, 47, 40.8)
    _arrow(ax, 58, 48.5, 52, 40.8)
    _arrow(ax, 74, 48.5, 57, 40.8)
    _arrow(ax, 90, 48.5, 84, 40.8)

    # Bottom Data + Verification Row
    _box(ax, 18, 5, 34, 14, "SQLite Warehouse (business_intelligence.db)\n5 Normalized Tables | 9,994 Order Items | $2,297,200.86", PALETTE["slate"], PALETTE["slate_fill"])
    _box(ax, 57, 5, 40, 14, "Evidence & Verification Gate\nEvidenceBuilder + RecommendationEngine\nNumeric/ID/Date Audit + Deterministic Fallback", PALETTE["purple"], PALETTE["purple_fill"])

    _arrow(ax, 46, 26.5, 38, 19.8)
    _arrow(ax, 61, 26.5, 70, 19.8)
    _arrow(ax, 97, 56, 99, 56, style="-")
    _arrow(ax, 99, 56, 99, 12, style="-")
    _arrow(ax, 99, 12, 97.5, 12)
    _save(fig, "01_high_level_architecture")


def render_04_dfd_level_0():
    fig, ax = _new_fig(12, 5.2, "Data Flow Diagram — Level 0 (Context Diagram)")
    _box(ax, 4, 34, 22, 24, "Business User\n(Analyst / Stakeholder)\nNL Questions & Filters", PALETTE["navy"], PALETTE["blue_fill"])
    _box(ax, 38, 30, 26, 32, "0.0\nSmartBI System\nSQLite + ML + RAG +\nGemini Copilot", PALETTE["teal"], PALETTE["teal_fill"])
    _box(ax, 75, 54, 21, 22, "Google Gemini API\n(Structured JSON)\nSQL & Insight Drafts", PALETTE["purple"], PALETTE["purple_fill"])
    _box(ax, 75, 16, 21, 22, "Sample Superstore\nCSV / SQLite / RAG\n(9,994 Rows, 36 Docs)", PALETTE["amber"], PALETTE["amber_fill"])

    _arrow(ax, 26.5, 51, 37.5, 51, "NL Query & Scope")
    _arrow(ax, 37.5, 41, 26.5, 41, "Verified Evidence & Charts")
    _arrow(ax, 64.5, 56, 74.5, 65, "Schema / Evidence")
    _arrow(ax, 74.5, 59, 64.5, 50, "SQL / Verified Text")
    _arrow(ax, 64.5, 36, 74.5, 29, "Validated Read SQL")
    _arrow(ax, 74.5, 23, 64.5, 30, "Fact Rows & Context")
    _save(fig, "04_dfd_level_0")


def render_05_dfd_level_1():
    fig, ax = _new_fig(13, 7.6, "Data Flow Diagram — Level 1 (Core Process Decomposition)")
    _box(ax, 3, 74, 18, 12, "User Input\nNL Query / Filters", PALETTE["navy"], PALETTE["blue_fill"])
    _box(ax, 27, 74, 23, 12, "1.0 Scope & Intent\nScopeValidator +\nIntentClassifier", PALETTE["purple"], PALETTE["purple_fill"])
    _box(ax, 57, 74, 20, 12, "2.0 Text-to-SQL\nGemini + sqlglot\nSafety Validator", PALETTE["teal"], PALETTE["teal_fill"])
    _box(ax, 81, 74, 16, 12, "3.0 Read-Only\nSQLite Engine", PALETTE["green"], PALETTE["green_fill"])

    _arrow(ax, 21.5, 80, 26.5, 80)
    _arrow(ax, 50.5, 80, 56.5, 80)
    _arrow(ax, 77.5, 80, 80.5, 80)

    _box(ax, 5, 45, 22, 14, "4.0 BI Analytics\nKPIs, Regions, Trends\n& Discount Impact", PALETTE["blue_fill"] and PALETTE["navy"], PALETTE["blue_fill"])
    _box(ax, 30, 45, 22, 14, "5.0 Deep Learning\nLSTM Forecast (lb=6)\n1D-CNN Anomaly AE", PALETTE["amber"], PALETTE["amber_fill"])
    _box(ax, 55, 45, 20, 14, "6.0 RAG Engine\nall-MiniLM-L6-v2 +\nChromaDB Top-K", PALETTE["teal"], PALETTE["teal_fill"])
    _box(ax, 78, 45, 19, 14, "7.0 Investigator\nDimension Drill-Down\nBennet Decomposition", PALETTE["navy"], PALETTE["blue_fill"])

    _arrow(ax, 38, 73.5, 16, 59.8)
    _arrow(ax, 40, 73.5, 41, 59.8)
    _arrow(ax, 42, 73.5, 65, 59.8)
    _arrow(ax, 44, 73.5, 87, 59.8)

    _box(ax, 8, 12, 26, 16, "D1/D2/D3 Data Stores\nbusiness_intelligence.db\nmodels/ (.keras)\nrag/chroma_db/", PALETTE["slate"], PALETTE["slate_fill"])
    _box(ax, 40, 12, 27, 16, "8.0 Evidence & Audit Gate\nEvidenceBuilder + Rule Audit\nResponseValidator +\nDeterministic Fallback", PALETTE["red"], PALETTE["red_fill"])
    _box(ax, 73, 12, 24, 16, "9.0 Dashboard UI\n3-Section Output:\nDB Facts | RAG | Model\n+ Plotly Charts", PALETTE["green"], PALETTE["green_fill"])

    _arrow(ax, 16, 44.5, 18, 28.8)
    _arrow(ax, 41, 44.5, 24, 28.8)
    _arrow(ax, 18, 44.5, 48, 28.8)
    _arrow(ax, 41, 44.5, 50, 28.8)
    _arrow(ax, 65, 44.5, 55, 28.8)
    _arrow(ax, 87, 44.5, 61, 28.8)
    _arrow(ax, 67.5, 20, 72.5, 20)
    _save(fig, "05_dfd_level_1")


def render_06_database_er_diagram():
    fig, ax = _new_fig(12.5, 7.2, "Normalized SQLite Warehouse ER Schema (5 Tables, 9,994 Order Items)")
    _box(
        ax,
        4,
        62,
        24,
        24,
        "CUSTOMERS (793 rows)\nPK: customer_id (TEXT)\ncustomer_name (TEXT)\nsegment (TEXT)",
        PALETTE["navy"],
        PALETTE["blue_fill"],
        fontsize=8.2,
    )
    _box(
        ax,
        4,
        14,
        24,
        28,
        "LOCATIONS (632 rows)\nPK: location_id (INTEGER)\ncountry, city, state\npostal_code, region",
        PALETTE["navy"],
        PALETTE["blue_fill"],
        fontsize=8.2,
    )
    _box(
        ax,
        37,
        36,
        25,
        30,
        "ORDERS (5,009 rows)\nPK: order_id (TEXT)\norder_date, ship_date\nship_mode (TEXT)\nFK: customer_id -> CUSTOMERS\nFK: location_id -> LOCATIONS",
        PALETTE["teal"],
        PALETTE["teal_fill"],
        fontsize=8.2,
    )
    _box(
        ax,
        70,
        54,
        26,
        30,
        "ORDER_ITEMS (9,994 rows)\nPK: row_id (INTEGER)\nFK: order_id -> ORDERS\nFK: product_id -> PRODUCTS\nproduct_name, sales, quantity,\ndiscount, profit",
        PALETTE["purple"],
        PALETTE["purple_fill"],
        fontsize=8.2,
    )
    _box(
        ax,
        70,
        14,
        26,
        26,
        "PRODUCTS (1,862 rows)\nPK: product_id (TEXT)\ncategory, sub_category\nproduct_name (Canonical)",
        PALETTE["amber"],
        PALETTE["amber_fill"],
        fontsize=8.2,
    )
    _arrow(ax, 28.5, 72, 36.5, 58, "1 : N places")
    _arrow(ax, 28.5, 28, 36.5, 44, "1 : N ships_to")
    _arrow(ax, 62.5, 55, 69.5, 66, "1 : N contains")
    _arrow(ax, 83, 40.8, 83, 53.5, "1 : N referenced_in")
    _save(fig, "06_database_er_diagram")


def render_07_text_to_sql_workflow():
    fig, ax = _new_fig(12.5, 5.8, "Text-to-SQL Generation & 4-Layer Safety Validation Pipeline")
    steps = [
        (3, 62, 17, 18, "1. NL Question\nUser prompt +\nConversation history", PALETTE["navy"], PALETTE["blue_fill"]),
        (24, 62, 20, 18, "2. Schema Prompt\n5-Table schema +\nfew-shot SQL rules", PALETTE["purple"], PALETTE["purple_fill"]),
        (48, 62, 20, 18, "3. Gemini SQL Gen\nStructured SQL + notes\n(offline pattern fallback)", PALETTE["teal"], PALETTE["teal_fill"]),
        (72, 62, 24, 18, "4. Safety Check\nsqlglot AST parser +\nSELECT/WITH allowlist", PALETTE["red"], PALETTE["red_fill"]),
    ]
    for sx, sy, sw, sh, txt, ec, fc in steps:
        _box(ax, sx, sy, sw, sh, txt, ec, fc, fontsize=8.0)
    _arrow(ax, 20.5, 71, 23.5, 71)
    _arrow(ax, 44.5, 71, 47.5, 71)
    _arrow(ax, 68.5, 71, 71.5, 71)

    _box(ax, 72, 20, 24, 20, "Blocked / Unsafe\nReject DML/DDL, multi-stmt,\nPRAGMA, SQLite system tables", PALETTE["red"], PALETTE["red_fill"], fontsize=8.0)
    _box(ax, 40, 20, 26, 20, "5. Read-Only Execution\n?mode=ro + query_only=ON\nset_authorizer + LIMIT 500 + 5s", PALETTE["green"], PALETTE["green_fill"], fontsize=8.0)
    _box(ax, 6, 20, 28, 20, "6. Verified Result Table\nFormatted DataFrame +\nExact SQL Trace in UI", PALETTE["navy"], PALETTE["blue_fill"], fontsize=8.0)

    _arrow(ax, 84, 61.5, 84, 40.8, "Fail")
    _arrow(ax, 72, 61.5, 56, 40.8, "Pass")
    _arrow(ax, 39.5, 30, 34.5, 30)
    _save(fig, "07_text_to_sql_workflow")


def render_08_lstm_forecasting_workflow():
    fig, ax = _new_fig(12.5, 6.2, "LSTM Monthly Sales Forecasting & Honest Baseline Comparison")
    _box(ax, 3, 66, 20, 18, "SQLite Order Items\n2014-01 to 2017-12\nn = 48 Monthly Totals", PALETTE["navy"], PALETTE["blue_fill"])
    _box(ax, 27, 66, 21, 18, "Chronological Split\nTrain: 24m (2014-15)\nVal: 12m (2016)\nTest: 12m (2017)", PALETTE["teal"], PALETTE["teal_fill"])
    _box(ax, 52, 66, 21, 18, "Supervised Windows\nlookback = 6, horizon = 1\nMinMaxScaler (Train Fit)\n9-feature matrix (18 train)", PALETTE["purple"], PALETTE["purple_fill"])
    _box(ax, 77, 66, 20, 18, "LSTM Architecture\nLSTM(8) + Dense(1)\n329 Params | EarlyStop\n100 epochs (8.92s CPU)", PALETTE["amber"], PALETTE["amber_fill"])

    _arrow(ax, 23.5, 75, 26.5, 75)
    _arrow(ax, 48.5, 75, 51.5, 75)
    _arrow(ax, 73.5, 75, 76.5, 75)

    _box(ax, 8, 20, 38, 24, "Traditional Baselines (Evaluated on 2017 Test)\nSeasonal Naive (t-12): MAE $15,467.89 | RMSE $18,985.70\nRolling Mean-3 | Exponential Smoothing | Linear Trend\nFixed 3M Horizon: Seasonal Naive MAE $15,467.89", PALETTE["green"], PALETTE["green_fill"], fontsize=8.0)
    _box(ax, 53, 20, 42, 24, "Honest Comparison & Runtime Artifact\nLSTM Test MAE: $21,434.01 | RMSE: $28,778.11\nWinner Reported Honestly: seasonal_naive\n(due to n=18 training sequences on 48-month total)\nBoth Forecasts Exposed in Forecasting UI", PALETTE["slate"], PALETTE["slate_fill"], fontsize=8.0)

    _arrow(ax, 37.5, 65.5, 28, 44.8)
    _arrow(ax, 87, 65.5, 74, 44.8)
    _arrow(ax, 46.5, 32, 52.5, 32)
    _save(fig, "08_lstm_forecasting_workflow")


def render_09_cnn_autoencoder_architecture():
    fig, ax = _new_fig(12.5, 6.4, "1D-CNN Autoencoder Anomaly Detection & Statistical Baseline")
    _box(ax, 3, 66, 21, 18, "Daily Sales Series\n2014-01 to 2017-12\n7D Sliding Windows\n(1,458 calendar days)", PALETTE["navy"], PALETTE["blue_fill"])
    _box(ax, 27, 66, 21, 18, "Encoder Conv Block\nConv1D(filters=8, k=3)\nBatchNorm + ReLU\nMaxPool1D(2) -> Latent", PALETTE["purple"], PALETTE["purple_fill"])
    _box(ax, 52, 66, 21, 18, "Decoder Block\nUpSampling1D(2)\nConv1D(1, k=3, linear)\nTotal Params: 114", PALETTE["teal"], PALETTE["teal_fill"])
    _box(ax, 77, 66, 20, 18, "Reconstruction Score\nMSE(Window, Recon)\nThreshold = 0.013993\n(Val P95 Calibration)", PALETTE["amber"], PALETTE["amber_fill"])

    _arrow(ax, 24.5, 75, 26.5, 75)
    _arrow(ax, 48.5, 75, 51.5, 75)
    _arrow(ax, 73.5, 75, 76.5, 75)

    _box(ax, 6, 18, 40, 26, "Independent Synthetic Benchmark (seed=202, 2017)\nn = 364 days | 29 Synthetic Anomalies (Spikes, Clusters, Drops)\n1D-CNN: P=0.3333, R=0.6207, F1=0.4337 (TP=18, FP=36)\nDrop Anomaly Recall = 0.0% (Reported Honestly)", PALETTE["red"], PALETTE["red_fill"], fontsize=8.0)
    _box(ax, 52, 18, 44, 26, "Robust Rolling Z-Score Baseline & Historical Scan\nRolling Median + MAD (win=21, |z| >= 2.5)\nSeed=202 Baseline: P=0.8095, R=0.5862, F1=0.6800 (TP=17, FP=4)\n110 Historical Anomalies Flagged -> Investigator Handoff", PALETTE["green"], PALETTE["green_fill"], fontsize=8.0)

    _arrow(ax, 87, 65.5, 27, 44.8)
    _arrow(ax, 38, 65.5, 72, 44.8)
    _arrow(ax, 46.5, 31, 51.5, 31)
    _save(fig, "09_cnn_autoencoder_architecture")


def render_10_rag_retrieval_pipeline():
    fig, ax = _new_fig(12.5, 5.8, "Local RAG Knowledge Base Ingestion & Retrieval Pipeline")
    _box(ax, 3, 62, 18, 20, "Knowledge Corpus\n36 Markdown Docs\nCategories: Playbooks,\nGlossary, Catalog", PALETTE["navy"], PALETTE["blue_fill"])
    _box(ax, 25, 62, 19, 20, "Header-Aware Chunker\nSection Splits + Overlap\n-> 62 Indexed Chunks\nMetadata Preserved", PALETTE["teal"], PALETTE["teal_fill"])
    _box(ax, 48, 62, 23, 20, "Local Embeddings\nall-MiniLM-L6-v2\n384-dim Dense Vectors\n(L2 / Cosine Distance)", PALETTE["purple"], PALETTE["purple_fill"])
    _box(ax, 75, 62, 22, 20, "Persistent ChromaDB\nrag/chroma_db/\nCollection: smartbi_knowledge\nNo Cloud Embedding Calls", PALETTE["amber"], PALETTE["amber_fill"])

    _arrow(ax, 21.5, 72, 24.5, 72)
    _arrow(ax, 44.5, 72, 47.5, 72)
    _arrow(ax, 71.5, 72, 74.5, 72)

    _box(ax, 12, 18, 36, 22, "Semantic Query & Filtering\nQuery Text -> 384-d Vector -> Top-K Matches\nOptional Category Filter | Similarity + Source Title", PALETTE["blue_fill"] and PALETTE["navy"], PALETTE["blue_fill"])
    _box(ax, 54, 18, 36, 22, "Verified Retrieval Evaluation (n = 44 Queries)\nR@1 = 0.5985 | R@3 = 0.9091 | R@5 = 0.9621\nMRR = 0.9773 | Hit@5 = 1.0000 | Median 15.43 ms", PALETTE["green"], PALETTE["green_fill"])

    _arrow(ax, 86, 61.5, 72, 40.8)
    _arrow(ax, 60, 61.5, 32, 40.8)
    _arrow(ax, 48.5, 29, 53.5, 29)
    _save(fig, "10_rag_retrieval_pipeline")


def render_11_root_cause_investigator_workflow():
    fig, ax = _new_fig(12.5, 6.2, "Intelligent Root Cause Investigator Drill-Down Workflow")
    _box(ax, 3, 66, 21, 18, "Investigation Trigger\nMargin Drop | Anomaly Spike\nDiscount Loss | Period Delta", PALETTE["navy"], PALETTE["blue_fill"])
    _box(ax, 28, 66, 21, 18, "SQL-Safe Queries\nAll drill-down SQL checked\nby SQLSafetyValidator\nRead-Only SQLite Execution", PALETTE["red"], PALETTE["red_fill"])
    _box(ax, 53, 66, 21, 18, "5-Dimension Scan\nCategory, Sub-Category,\nRegion, Segment,\nDiscount Bucket", PALETTE["teal"], PALETTE["teal_fill"])
    _box(ax, 78, 66, 19, 18, "Driver Ranking\nContribution Shares &\nBennet Decomposition\n(Orders vs AOV Delta)", PALETTE["purple"], PALETTE["purple_fill"])

    _arrow(ax, 24.5, 75, 27.5, 75)
    _arrow(ax, 49.5, 75, 52.5, 75)
    _arrow(ax, 74.5, 75, 77.5, 75)

    _box(ax, 10, 18, 38, 24, "Reconciliation & RAG Grounding\nSum of Dimension Contributions == Net Change\nParity Target: 100% Exact Reconciliation\nRetrieves Matching Business Playbooks (ChromaDB)", PALETTE["green"], PALETTE["green_fill"], fontsize=8.0)
    _box(ax, 54, 18, 40, 24, "Phase 16 Investigation Benchmark (17 Scenarios)\nTop-1 Accuracy: 17/17 (1.0000) | Top-3: 1.0000\nReconciliation Parity: 1.0000\nAvg Execution Latency: 0.4067 s (18.82 SQL queries)", PALETTE["amber"], PALETTE["amber_fill"], fontsize=8.0)

    _arrow(ax, 87, 65.5, 32, 42.8)
    _arrow(ax, 48.5, 30, 53.5, 30)
    _save(fig, "11_root_cause_investigator_workflow")


def render_13_evidence_validation_fallback():
    fig, ax = _new_fig(12.5, 6.2, "Evidence Grounding, Numeric/ID Audit & Deterministic Fallback Gate")
    _box(ax, 3, 66, 22, 18, "Service Results\nSQLite Rows, KPI Dicts,\nForecast/CNN Metrics,\nInvestigator + RAG Hits", PALETTE["navy"], PALETTE["blue_fill"])
    _box(ax, 29, 66, 22, 18, "EvidenceBuilder\nPackages Verified Facts,\nAllowed Numeric Pool,\nEntity IDs & Date Bounds", PALETTE["teal"], PALETTE["teal_fill"])
    _box(ax, 55, 66, 20, 18, "InsightGenerator\nGemini Structured JSON\nSeparated 3 Sections\n(or Offline Generator)", PALETTE["purple"], PALETTE["purple_fill"])
    _box(ax, 79, 66, 18, 18, "ResponseValidator\nExtracts Numbers, Dates,\nIDs & Unsupported\nCausality Claims", PALETTE["amber"], PALETTE["amber_fill"])

    _arrow(ax, 25.5, 75, 28.5, 75)
    _arrow(ax, 51.5, 75, 54.5, 75)
    _arrow(ax, 75.5, 75, 78.5, 75)

    _box(ax, 12, 16, 36, 24, "Validation PASS\nEvery figure traces to Evidence Packet\nDisplays: Database Facts | Retrieved\nKnowledge | Model Interpretation", PALETTE["green"], PALETTE["green_fill"], fontsize=8.0)
    _box(ax, 54, 16, 42, 24, "Validation FAIL -> Deterministic Fallback\nStatus: VALIDATION_FAILED_FALLBACK\nRaw draft rejected_reasons sanitized/redacted\nReturns 100% deterministic verified facts only", PALETTE["red"], PALETTE["red_fill"], fontsize=8.0)

    _arrow(ax, 84, 65.5, 30, 40.8, "All Numbers Valid")
    _arrow(ax, 90, 65.5, 75, 40.8, "Unverified Claim Found")
    _save(fig, "13_evidence_validation_fallback_flowchart")


def render_12_sequence_diagram():
    fig, ax = _new_fig(13, 7.6, "End-to-End Business Assistant Query Execution Sequence")
    actors = [
        (8, "User / UI"),
        (27, "Assistant\nOrchestrator"),
        (48, "SQLite / Safe\nAnalytics"),
        (68, "ML & RAG\nServices"),
        (89, "Gemini + Guard\nValidator"),
    ]
    for ax_x, label in actors:
        _box(ax, ax_x - 7, 81, 14, 9, label, PALETTE["navy"], PALETTE["blue_fill"], fontsize=7.8)
        ax.plot([ax_x, ax_x], [10, 81], linestyle="--", color="#94A3B8", linewidth=1.1)

    msgs = [
        (73, 8, 27, "1. Ask NL business question", PALETTE["navy"]),
        (66, 27, 27, "2. Validate scope + classify intent", PALETTE["purple"]),
        (59, 27, 48, "3. Text-to-SQL + sqlglot safety + RO query", PALETTE["teal"]),
        (52, 48, 27, "4. Verified DataFrame & KPI facts", PALETTE["green"]),
        (45, 27, 68, "5. Forecast / CNN Anomaly / Investigator / RAG", PALETTE["amber"]),
        (38, 68, 27, "6. Predictions, drivers & playbook snippets", PALETTE["amber"]),
        (31, 27, 89, "7. Build Evidence Packet -> Gemini structured JSON", PALETTE["purple"]),
        (24, 89, 27, "8. Audit numbers/IDs/dates (or fallback)", PALETTE["red"]),
        (16, 27, 8, "9. Render 3-section answer + trace in UI", PALETTE["green"]),
    ]
    for y, x1, x2, txt, col in msgs:
        if x1 == x2:
            ax.text(x1 + 1.5, y, txt, ha="left", va="center", fontsize=7.7, fontweight="bold", color=col,
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=col, lw=0.8))
        else:
            _arrow(ax, x1, y, x2, y, txt, color=col)
    _save(fig, "12_ai_assistant_sequence_diagram")


def render_14_streamlit_dashboard_architecture():
    fig, ax = _new_fig(13, 6.8, "Streamlit 10-View Dashboard & Shared Cache Architecture")
    _box(ax, 38, 76, 26, 12, "app.py Entry Point\nSidebar Navigation + Global Date Range\n+ Category Filters + Runtime Status", PALETTE["navy"], PALETTE["blue_fill"])
    _box(ax, 33, 56, 36, 13, "app/state.py & app/service_registry.py\n@st.cache_resource (Singleton Services)\n@st.cache_data (Overview/KPIs 507.8 ms -> 1.27 ms)", PALETTE["teal"], PALETTE["teal_fill"])
    _arrow(ax, 51, 75.5, 51, 69.5)

    views_row1 = [
        (3, "1. Overview\nKPIs & Trends"),
        (22, "2. AI Copilot\n3-Part Answer"),
        (41, "3. Text-to-SQL\nSafe SQL Editor"),
        (60, "4. Sales Explorer\nSegments & Geo"),
        (79, "5. Profit & Disc.\nLeakage Matrix"),
    ]
    views_row2 = [
        (3, "6. Forecasting\nNaive vs LSTM"),
        (22, "7. Anomaly Lab\n1D-CNN vs Z"),
        (41, "8. Investigator\nBennet Drivers"),
        (60, "9. RAG Explorer\n36 Docs / Chroma"),
        (79, "10. Model Eval\nPhase 16 Audit"),
    ]
    for vx, vtxt in views_row1:
        _box(ax, vx, 32, 18, 15, vtxt, PALETTE["purple"], PALETTE["purple_fill"], fontsize=8.0)
        _arrow(ax, 51, 55.5, vx + 9, 47.8)
    for vx, vtxt in views_row2:
        _box(ax, vx, 10, 18, 15, vtxt, PALETTE["amber"], PALETTE["amber_fill"], fontsize=8.0)
        _arrow(ax, vx + 9, 31.5, vx + 9, 25.8, style="-")
    _save(fig, "14_streamlit_dashboard_architecture")


def main() -> None:
    render_01_high_level_architecture()
    render_04_dfd_level_0()
    render_05_dfd_level_1()
    render_06_database_er_diagram()
    render_07_text_to_sql_workflow()
    render_08_lstm_forecasting_workflow()
    render_09_cnn_autoencoder_architecture()
    render_10_rag_retrieval_pipeline()
    render_11_root_cause_investigator_workflow()
    render_12_sequence_diagram()
    render_13_evidence_validation_fallback()
    render_14_streamlit_dashboard_architecture()
    exported = sorted(p.name for p in OUT_DIR.glob("*"))
    print(f"Exported {len(exported)} diagram assets to {OUT_DIR}")


if __name__ == "__main__":
    main()
