"""Shared application shell for the workflow-oriented PeakSig interface."""

from __future__ import annotations

import copy
import hashlib
import io
import os
import shutil
import threading
import time
import zipfile
from html import escape
from pathlib import Path

import plotly.express as px
import streamlit as st

from config import database_defaults, database_id
from peaksig.plot_styling import apply_black_plot_text
from peaksig.validation import normalize_bed_chromosome_prefix

WORKFLOW_ROUTE_KEY = "_peaksig_workflow_route"
WORKFLOW_STATE_STORE_KEY = "_peaksig_workflow_states"
WORKFLOW_UPLOAD_STORE_KEY = "_peaksig_workflow_uploads"
WORKFLOW_RESTORED_ROUTE_KEY = "_peaksig_workflow_restored_route"

PLOTTING_METRIC_OPTIONS = ("GIGGLE Score", "Log2 Odds Ratio")

APP_ROOT = Path(__file__).resolve().parents[1]
PEAKSIG_LOGO = APP_ROOT / "assets" / "branding" / "peaksig-logo-full.svg"
COOKIE_NOTICE = (
    "PeakSig uses one essential session cookie to protect requests such as file uploads. "
    "It does not use tracking cookies."
)


def _initialize_widget_state(key: str, default_value) -> None:
    """Give a keyed widget one default without also passing a widget default."""
    if key not in st.session_state:
        st.session_state[key] = default_value


RUNTIME_NOTICE = (
    "Run time is affected by number of input peaks and database size. "
    "Analysis with an input BED with 100k coordinates runs for ~15 seconds "
    "on the larger ENCODE and Cistrome databases"
)

_PLOTLY_EXPORT_LOCK = threading.Lock()
_TRANSIENT_BROWSER_ERROR_MARKERS = (
    "browser seemed to close immediately",
    "browserfailederror",
)


def configure_plotly_export_browser() -> Path | None:
    """Point Kaleido at Chrome/Chromium when an explicit/system copy exists."""
    configured = os.environ.get("PEAKSIG_CHROME_PATH") or os.environ.get("BROWSER_PATH")
    if configured:
        candidate = Path(configured).expanduser()
        if candidate.is_file():
            os.environ["BROWSER_PATH"] = str(candidate)
            return candidate

    candidates = [
        Path(found)
        for command in (
            "google-chrome-stable",
            "google-chrome",
            "chromium",
            "chromium-browser",
            "chrome",
        )
        if (found := shutil.which(command))
    ]
    candidates.extend(
        [
            Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
            Path("/Applications/Chromium.app/Contents/MacOS/Chromium"),
            Path("/usr/bin/google-chrome-stable"),
            Path("/usr/bin/google-chrome"),
            Path("/usr/bin/chromium"),
            Path("/usr/bin/chromium-browser"),
            Path("/snap/bin/chromium"),
        ]
    )
    for candidate in candidates:
        if candidate.is_file():
            os.environ["BROWSER_PATH"] = str(candidate)
            return candidate
    return None


def _to_image_with_retry(figure, *, attempts: int = 3, **kwargs) -> bytes:
    """Retry only Choreographer's known transient browser-start failure."""
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            return figure.to_image(**kwargs)
        except Exception as exc:
            last_error = exc
            message = str(exc).lower()
            transient = any(marker in message for marker in _TRANSIENT_BROWSER_ERROR_MARKERS)
            if not transient or attempt + 1 >= attempts:
                raise
            time.sleep(0.5 * (attempt + 1))
    assert last_error is not None
    raise last_error


def export_plotly_download_pair(figure, *, width: int, height: int) -> tuple[bytes, bytes]:
    """Serialize browser launches and prepare SVG/PNG with cold-start retries."""
    apply_black_plot_text(figure)
    configure_plotly_export_browser()
    with _PLOTLY_EXPORT_LOCK:
        svg = _to_image_with_retry(
            figure,
            format="svg",
            width=width,
            height=height,
        )
        png = _to_image_with_retry(
            figure,
            format="png",
            width=width,
            height=height,
            scale=2,
        )
    return svg, png


def export_plotly_svg(figure, *, width: int, height: int) -> bytes:
    """Prepare one SVG using the same guarded browser path as page downloads."""
    apply_black_plot_text(figure)
    configure_plotly_export_browser()
    with _PLOTLY_EXPORT_LOCK:
        return _to_image_with_retry(
            figure,
            format="svg",
            width=width,
            height=height,
        )


def render_runtime_notice() -> None:
    """Show the initial-workflow runtime guidance in a yellow notice."""
    st.warning(RUNTIME_NOTICE, icon="⏱️")


def clear_legacy_cookie_state() -> None:
    """Remove obsolete first-party cookies and preferences without setting new ones."""
    st.container(key="peaksig_cookie_cleanup").iframe(
        """
        <script>
        (() => {
          const appWindow = window.parent;
          try {
            const appDocument = appWindow.document;
            const cookies = appDocument.cookie.split(";").map((item) => item.trim());
            for (const name of ["peaksig_cookie_consent", "ajs_anonymous_id"]) {
              if (cookies.some((item) => item.startsWith(name + "="))) {
                appDocument.cookie = name + "=; Max-Age=0; Path=/; SameSite=Lax";
              }
            }
          } catch {
            // Cookie access may be restricted by the browser.
          }
          try {
            appWindow.localStorage.removeItem("peaksig_cookie_consent_v1");
            appWindow.localStorage.removeItem("ajs_anonymous_id");
          } catch {
            // Local storage may be blocked independently of cookies.
          }
        })();
        </script>
        """,
        height=1,
        width="stretch",
        tab_index=-1,
        alt="PeakSig legacy cookie cleanup",
    )


def _enable_refinement_click_away() -> None:
    """Close refinement expanders on outside clicks, but not from select menus."""
    st.container(key="peaksig_refinement_script", gap=None).html(
        """
        <script>
        (() => {
          if (window.peakSigRefinementClickAway) return;
          window.peakSigRefinementClickAway = true;
          document.addEventListener("click", (event) => {
            if (!event.isTrusted) return; // Closing via summary.click() must not close another panel.
            const target = event.target;
            if (!(target instanceof Element) || target.closest(
              '[data-baseweb="popover"], [data-baseweb="menu"], [role="listbox"], [role="option"]'
            )) return;
            for (const panel of document.querySelectorAll(
              '[class*="st-key-peaksig_refine_panels_"] details[open]'
            )) {
              if (!panel.contains(target)) {
                requestAnimationFrame(() => {
                  if (panel.isConnected && panel.open) panel.querySelector("summary")?.click();
                });
              }
            }
          }, true);
        })();
        </script>
        """,
        unsafe_allow_javascript=True,
    )


EPIGEN_LAB_THEME = {
    "primary": "#3B82C4",
    "primary_dark": "#27679D",
    "accent": "#EF3F43",
    "background": "#FFFFFF",
    "sidebar": "#FFFFFF",
    "surface": "#FFFFFF",
    "input": "#F0F2F6",
    "text": "#111827",
    "muted": "#5B6573",
    "border": "#D8E7F2",
    "plot_palette": [
        "#3B82C4", "#EF3F43", "#73B7E3", "#F58B8E", "#205B86",
        "#7A5BA7", "#43A58D", "#E5A43A", "#8A98A8", "#C95B9C",
    ],
}


def get_active_color_scheme() -> dict:
    """Return PeakSig's single Epigen Lab visual theme."""
    return EPIGEN_LAB_THEME


def apply_interface_theme(*, hybrid: bool = False) -> None:
    """Apply the Epigen palette and optional results-forward hybrid shell."""
    theme = get_active_color_scheme()
    px.colors.qualitative.Plotly = list(theme["plot_palette"])
    px.defaults.color_discrete_sequence = list(theme["plot_palette"])
    st.html(
        f"""
        <style>
        html {{
            font-size: 16px !important;
            -webkit-text-size-adjust: 100%;
            text-size-adjust: 100%;
        }}
        :root {{
            --peaksig-primary: {theme['primary']};
            --peaksig-primary-dark: {theme['primary_dark']};
            --peaksig-accent: {theme['accent']};
            --peaksig-background: {theme['background']};
            --peaksig-sidebar: {theme['sidebar']};
            --peaksig-surface: {theme['surface']};
            --peaksig-input: {theme['input']};
            --peaksig-text: {theme['text']};
            --peaksig-muted: {theme['muted']};
            --peaksig-border: {theme['border']};
        }}
        .stApp {{
            background: var(--peaksig-background);
            color: var(--peaksig-text);
        }}
        [data-testid="stSidebar"] {{
            background: var(--peaksig-sidebar);
            border-right: 1px solid var(--peaksig-border);
        }}
        [data-testid="stSidebarHeader"] {{
            min-height: 4.75rem;
            align-items: center;
        }}
        [data-testid="stSidebarHeader"] [data-testid="stLogo"] {{
            width: 11.5rem !important;
            height: auto !important;
            max-width: calc(100% - 2.25rem) !important;
            margin-block: 0 !important;
        }}
        [data-testid="stHeader"] {{
            display: block !important;
            position: fixed !important;
            top: 0 !important;
            left: 0 !important;
            right: 0 !important;
            height: 0 !important;
            min-height: 0 !important;
            padding: 0 !important;
            background: transparent !important;
            pointer-events: none;
            overflow: visible !important;
            z-index: 100001 !important;
        }}
        /* Streamlit moves this control into the header after the sidebar is
           collapsed. The header remains zero-height, but the reopen button
           must stay interactive in every browser. */
        [data-testid="stExpandSidebarButton"] {{
            display: flex !important;
            position: fixed !important;
            top: 0.4rem !important;
            left: 0.4rem !important;
            width: auto !important;
            min-width: 19.5rem !important;
            height: 2.6rem !important;
            align-items: center !important;
            justify-content: flex-start !important;
            gap: 0.15rem !important;
            padding-right: 0.75rem !important;
            pointer-events: auto !important;
            background: #FFF0F1 !important;
            border: 2px solid var(--peaksig-accent) !important;
            border-radius: 0.65rem !important;
            box-shadow: 0 5px 18px rgba(239, 63, 67, 0.24) !important;
            z-index: 100002 !important;
        }}
        [data-testid="stExpandSidebarButton"]::after {{
            content: "Expand sidebar to access analysis options";
            color: #9F1D24;
            font-size: 0.88rem;
            font-weight: 800;
            line-height: 1;
            white-space: nowrap;
            pointer-events: none;
        }}
        [data-testid="stExpandSidebarButton"] button {{
            flex: 0 0 2.35rem !important;
            width: 2.35rem !important;
            height: 2.6rem !important;
            padding: 0 !important;
            color: #9F1D24 !important;
        }}
        [data-testid="stExpandSidebarButton"] button span,
        [data-testid="stExpandSidebarButton"] button svg {{
            color: #9F1D24 !important;
            fill: #9F1D24 !important;
        }}
        [data-testid="stDecoration"],
        [data-testid="stAppDeployButton"],
        [data-testid="stMainMenu"] {{
            display: none !important;
        }}
        /* Remove legacy cookies without reserving visible space for the iframe. */
        .st-key-peaksig_cookie_cleanup {{
            position: absolute !important;
            width: 0 !important;
            height: 0 !important;
            min-height: 0 !important;
            margin: 0 !important;
            padding: 0 !important;
            overflow: hidden !important;
            pointer-events: none !important;
        }}
        .st-key-peaksig_cookie_cleanup [data-testid="stIFrame"] {{
            width: 0 !important;
            height: 0 !important;
            min-height: 0 !important;
            margin: 0 !important;
            padding: 0 !important;
        }}
        [data-testid="stLayoutWrapper"]:has(> .st-key-peaksig_cookie_cleanup) {{
            position: absolute !important;
            width: 0 !important;
            height: 0 !important;
        }}
        [data-testid="stStatusWidget"] {{
            display: none !important;
        }}
        .stApp[data-test-script-state="running"]::after {{
            content: "RUNNING…";
            position: fixed !important;
            top: 1rem !important;
            right: 1.25rem !important;
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
            gap: 0.65rem !important;
            min-width: 11.5rem;
            min-height: 4rem;
            padding: 0.75rem 1.15rem !important;
            color: var(--peaksig-primary-dark) !important;
            font-size: 1rem;
            font-weight: 800;
            letter-spacing: 0.055em;
            background: rgba(78, 184, 235, 0.22) !important;
            border: 1px solid rgba(39, 103, 157, 0.24) !important;
            border-radius: 0.9rem !important;
            box-shadow: 0 8px 24px rgba(18, 66, 102, 0.12) !important;
            backdrop-filter: blur(9px);
            -webkit-backdrop-filter: blur(9px);
            z-index: 1000000 !important;
        }}
        h1, h2, h3, h4, h5, h6 {{ color: var(--peaksig-text); }}
        a {{ color: var(--peaksig-primary); }}
        [data-testid="stCaptionContainer"], .stCaption {{ color: var(--peaksig-muted); }}
        [data-testid="stSidebar"] .stButton > button[kind="primary"] {{
            background: var(--peaksig-primary);
            border-color: var(--peaksig-primary);
            box-shadow: inset 4px 0 0 var(--peaksig-accent);
        }}
        .stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"],
        .st-key-btn_run_t5_enrich button[kind="primary"] {{
            background: var(--peaksig-primary);
            border-color: var(--peaksig-primary);
        }}
        .stButton > button[kind="primary"]:hover,
        .stDownloadButton > button[kind="primary"]:hover,
        .st-key-btn_run_t5_enrich button[kind="primary"]:hover {{
            background: var(--peaksig-primary-dark);
            border-color: var(--peaksig-primary-dark);
        }}
        .stButton > button[kind="secondary"]:hover {{
            color: var(--peaksig-primary);
            border-color: var(--peaksig-primary);
        }}
        [data-testid="stExpander"], [data-testid="stVerticalBlockBorderWrapper"] {{
            background: var(--peaksig-surface);
            border-color: var(--peaksig-border);
        }}
        [data-testid="stFileUploaderDropzone"] {{
            background: var(--peaksig-input);
            border-color: var(--peaksig-border);
        }}
        [data-baseweb="select"] > div:focus-within,
        [data-baseweb="input"] > div:focus-within {{
            border-color: var(--peaksig-primary);
            box-shadow: 0 0 0 1px var(--peaksig-primary);
        }}
        </style>
        """,
    )
    if hybrid:
        st.html(
            """
            <style>
            /* Hybrid workspace: compact controls with publication-scale results. */
            .block-container,
            [data-testid="stMainBlockContainer"] {
                width: 100% !important;
                max-width: none !important;
                padding-top: 0 !important;
                padding-right: clamp(1.25rem, 1.5vw, 2rem) !important;
                padding-bottom: 4rem;
                padding-left: clamp(1.25rem, 1.5vw, 2rem) !important;
            }
            /* Leave room only when the fixed sidebar reopen control is visible. */
            .stApp:has([data-testid="stExpandSidebarButton"]) [data-testid="stMainBlockContainer"] {
                padding-top: 3.2rem !important;
            }
            [data-testid="stSidebar"] { min-width: 17rem; }
            [data-testid="stSidebarHeader"] {
                position: absolute !important;
                top: 0.25rem !important;
                right: 0.25rem !important;
                z-index: 20 !important;
                width: 2.25rem !important;
                height: 2.25rem !important;
                min-height: 0 !important;
                padding: 0 !important;
                padding-bottom: 0 !important;
            }
            [data-testid="stSidebarUserContent"] {
                padding-top: 0 !important;
            }
            [data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 0.55rem; }
            [data-testid="stSidebar"] .stButton > button {
                min-height: 2.35rem;
                text-align: left;
                justify-content: flex-start;
                border-radius: 0.55rem;
            }
            [data-testid="stSidebar"] .stButton > button[kind="primary"] {
                box-shadow: inset 4px 0 0 var(--peaksig-accent);
            }
            [data-testid="stSidebar"] details { border-radius: 0.65rem; }
            .peaksig-command-bar {
                position: sticky;
                top: 0.35rem;
                z-index: 50;
                display: flex;
                align-items: center;
                gap: 0.7rem;
                min-height: 2.8rem;
                margin: 0 0 1.25rem;
                padding: 0.55rem 0.8rem;
                background: rgba(255, 255, 255, 0.96);
                border: 1px solid var(--peaksig-border);
                border-radius: 0.7rem;
                box-shadow: 0 4px 16px rgba(32, 91, 134, 0.07);
                backdrop-filter: blur(10px);
            }
            .peaksig-wordmark {
                color: var(--peaksig-primary-dark);
                font-size: 0.94rem;
                font-weight: 800;
                letter-spacing: 0.01em;
            }
            .peaksig-command-divider {
                width: 1px;
                height: 1.3rem;
                background: var(--peaksig-border);
            }
            .peaksig-command-item {
                color: var(--peaksig-muted);
                font-size: 0.78rem;
                font-weight: 600;
            }
            .peaksig-status-dot {
                display: inline-block;
                width: 0.48rem;
                height: 0.48rem;
                margin-right: 0.35rem;
                border-radius: 50%;
                background: #28A56A;
            }
            .peaksig-page-header { padding-top: 0.3rem; }
            .peaksig-page-header > .peaksig-page-heading {
                margin: 0;
                padding: 0;
                color: var(--peaksig-text);
                font-size: clamp(2rem, 3vw, 3.2rem);
                font-weight: 780;
                letter-spacing: -0.045em;
                line-height: 1.04;
            }
            .peaksig-page-header > .peaksig-page-description {
                max-width: 68rem;
                margin: 0.35rem 0 0;
                color: var(--peaksig-muted);
                font-size: 1.02rem;
                line-height: 1.4;
            }
            [data-testid="stMetric"],
            [data-testid="stPlotlyChart"],
            [data-testid="stDataFrame"],
            [data-testid="stTable"] {
                background: #FFFFFF;
                border: 1px solid var(--peaksig-border);
                border-radius: 0.8rem;
                box-shadow: 0 3px 14px rgba(32, 91, 134, 0.045);
            }
            [data-testid="stMetric"] { padding: 0.9rem 1rem; }
            [data-testid="stPlotlyChart"] { padding: 0.35rem; }
            [data-testid="stDataFrame"], [data-testid="stTable"] { overflow: hidden; }
            [data-testid="stVerticalBlockBorderWrapper"] {
                border-radius: 0.8rem;
                box-shadow: 0 3px 14px rgba(32, 91, 134, 0.035);
            }
            .stTabs [data-baseweb="tab-list"] {
                gap: 0.35rem;
                border-bottom: 1px solid var(--peaksig-border);
            }
            .stTabs [data-baseweb="tab"] {
                min-height: 2.7rem;
                padding-inline: 1rem;
                font-weight: 650;
            }
            .stDownloadButton > button { font-weight: 700; }
            @media (max-width: 900px) {
                .block-container,
                [data-testid="stMainBlockContainer"] {
                    padding-right: 1rem !important;
                    padding-left: 1rem !important;
                }
                .peaksig-command-bar { position: static; flex-wrap: wrap; }
            }
            </style>
            """,
        )
    clear_legacy_cookie_state()
    st.html(
        """<style>
        [data-testid="stLayoutWrapper"]:has(> .st-key-peaksig_refinement_script),
        .st-key-peaksig_refinement_script { display: none !important; }
        </style>"""
    )
    _enable_refinement_click_away()


WORKFLOW_STATE_PREFIXES = {
    "region_enrichment": ("s_", "t1_", "tab1_"),
    "gene_centric": ("t5_", "tab5_", "n_total_a_t5", "n_total_b_t5"),
    "single_locus": ("sl_", "tab7_"),
    "multi_sample": ("mb_", "tab3_"),
    "pseudobulk": ("pb_", "tab4_"),
    "gwas": ("t8_", "tab8_"),
    "liftover": ("t6_", "tab6_"),
    "rsid_converter": ("rsid_",),
    "tcga": ("t9_", "tab9_"),
    "manual": ("manual_",),
    "info_help": ("info_help_",),
}


WORKFLOW_GROUPS = (
    (
        "Enrichment",
        (
            ("region_enrichment", "Reference Enrichment"),
            ("gene_centric", "Gene-Centric Enrichment"),
            ("single_locus", "Locus Explorer"),
        ),
    ),
    (
        "Matrices & profiles",
        (
            ("multi_sample", "Pattern Enrichment"),
            ("pseudobulk", "[Pseudo]bulk Profiling"),
            ("gwas", "Epigenetic Context Explorer"),
        ),
    ),
    (
        "Utilities & data",
        (
            ("liftover", "Genome Build Conversion"),
            ("rsid_converter", "rsID to BED Conversion"),
            ("tcga", "TCGA Expression Explorer"),
        ),
    ),
    (
        "Help",
        (
            ("manual", "Manual & tutorials"),
            ("info_help", "Info & Help"),
        ),
    ),
)


WORKFLOW_META = {
    "home": {
        "category": "Workflow guide",
        "title": "Choose your PeakSig workflow",
        "description": "Match your input and biological question to the most suitable PeakSig analysis.",
        "stages": ("Choose input", "Choose question", "Open workflow", "Analyze"),
    },
    "region_enrichment": {
        "category": "Enrichment",
        "title": "Reference Enrichment",
        "description": "Compare query regions with genomic reference collections and interpret enriched biological contexts.",
        "stages": ("Input", "Configure", "Explore results", "Export"),
    },
    "gene_centric": {
        "category": "Enrichment",
        "title": "Gene-Centric Enrichment",
        "description": "Generate target and background regions from genes before running PeakSig enrichment.",
        "stages": ("Define targets", "Generate regions", "Enrich", "Export"),
    },
    "single_locus": {
        "category": "Enrichment",
        "title": "Locus Explorer",
        "description": "Inspect reference-track evidence around one genomic coordinate or gene.",
        "stages": ("Specify locus", "Configure", "Explore evidence", "Export"),
    },
    "multi_sample": {
        "category": "Matrices & profiles",
        "title": "Pattern Enrichment",
        "description": "Assign binary genomic patterns and discover enriched epigenetic contexts across samples.",
        "stages": ("Ingest", "Assign patterns", "Discover drivers", "Export"),
    },
    "pseudobulk": {
        "category": "Matrices & profiles",
        "title": "[Pseudo]bulk Profiling",
        "description": "Filter and cluster continuous bulk or pseudobulk signal matrices, then annotate the resulting signatures.",
        "stages": ("Ingest", "Filter & cluster", "Discover drivers", "Export"),
    },
    "gwas": {
        "category": "Matrices & profiles",
        "title": "Epigenetic Context Explorer",
        "description": "Build and interpret a locus-by-reference overlap matrix for risk-associated regions.",
        "stages": ("Build matrix", "Discover patterns", "Driver enrichment", "Validate & export"),
    },
    "liftover": {
        "category": "Utilities & data",
        "title": "Genome Build Conversion",
        "description": "Convert BED-like genomic intervals between supported reference assemblies.",
        "stages": ("Upload", "Choose assemblies", "Convert", "Download"),
    },
    "rsid_converter": {
        "category": "Utilities & data",
        "title": "rsID to BED Conversion",
        "description": "Map dbSNP rsIDs to expanded human hg38 BED intervals.",
        "stages": ("Enter rsIDs", "Set expansion", "Map to hg38", "Download"),
    },
    "tcga": {
        "category": "Utilities & data",
        "title": "TCGA Expression Explorer",
        "description": "Inspect pan-cancer expression distributions and available survival associations.",
        "stages": ("Choose gene", "Compare cohorts", "Survival", "Export"),
    },
    "manual": {
        "category": "Help & information",
        "title": "PeakSig Manual & Tutorials",
        "description": "Learn how to prepare inputs, choose an analysis, interpret results, and report reproducible PeakSig findings.",
        "stages": ("Start", "Choose workflow", "Interpret", "Report"),
    },
    "info_help": {
        "category": "Help & information",
        "title": "Info & Help",
        "description": "Review reference collections, reproducibility guidance, limitations, and troubleshooting support.",
        "stages": ("Contact", "References", "Limitations", "Support"),
    },
}


def render_plotting_metric_selector(
    *,
    key: str,
    label: str = "Select Plotting Metric",
) -> tuple[str, str]:
    """Render the shared enrichment-metric dropdown and return its data column."""
    legacy_value = st.session_state.get(key)
    if legacy_value == "Log2(Odds Ratio)":
        st.session_state[key] = "Log2 Odds Ratio"
    elif legacy_value not in (None, *PLOTTING_METRIC_OPTIONS):
        st.session_state[key] = "GIGGLE Score"
    _initialize_widget_state(key, "GIGGLE Score")

    selected_metric = st.selectbox(
        label,
        options=PLOTTING_METRIC_OPTIONS,
        key=key,
        help="Changes the metric used for ranking and plotting the stored enrichment results.",
    )
    metric_column = "giggle_score" if selected_metric == "GIGGLE Score" else "Log2OR"
    return selected_metric, metric_column


def create_refinement_panels(*, key_prefix: str, show_annotation_filters: bool = True):
    """Place optional annotation filters and plot settings on one row."""
    panels = st.container(key=f"peaksig_refine_panels_{key_prefix}", gap=None)
    if not show_annotation_filters:
        return None, panels
    filters, plot = panels.columns(2, gap="small")
    return filters.expander("Annotation filters", key=f"{key_prefix}_annotation_filters"), plot


def render_boxplot_controls(
    *,
    key_prefix: str,
    label: str = "Plot settings",
    metric_key: str | None = None,
    expander_key: str | None = None,
    dot_size_key: str | None = None,
) -> tuple[str | None, str | None]:
    """Render compact, workflow-local enrichment-plot controls."""
    selected_metric = None
    metric_column = None
    with st.expander(f"🎨 {label}", expanded=False, key=expander_key):
        st.caption(
            "Settings apply only to this analysis. CATlas and Fetal Lung have one "
            "track per cell type and are displayed as bar charts instead."
        )

        if metric_key is not None:
            selected_metric, metric_column = render_plotting_metric_selector(key=metric_key)

        if dot_size_key is not None:
            st.radio(
                "Dot Size Represents:",
                options=["Enrichment Score", "Number of Database Tracks"],
                horizontal=True,
                key=dot_size_key,
                help="Scale dots by enrichment strength or by the number of contributing reference tracks.",
            )

        col1, col2, col3 = st.columns(3)
        show_points_key = f"{key_prefix}_show_points"
        point_colors_key = f"{key_prefix}_point_colors"
        layer_key = f"{key_prefix}_layer"
        outliers_key = f"{key_prefix}_outliers"
        axis_scale_key = f"{key_prefix}_axis_scale"
        split_key = f"{key_prefix}_split"
        min_group_key = f"{key_prefix}_min_group_n"
        _initialize_widget_state(show_points_key, True)
        _initialize_widget_state(point_colors_key, "Metadata colors")
        _initialize_widget_state(layer_key, "Background")
        _initialize_widget_state(outliers_key, "Include outliers")
        _initialize_widget_state(axis_scale_key, "Linear")
        _initialize_widget_state(split_key, "None")
        _initialize_widget_state(min_group_key, 5)

        col1.checkbox(
            "Show sample points",
            key=show_points_key,
            help="Show every database track/sample contributing to each displayed box.",
        )
        col2.selectbox(
            "Point appearance",
            options=["Metadata colors", "Monochrome"],
            key=point_colors_key,
            help="Metadata colors use classification for fill and cancer status for borders.",
        )
        col3.selectbox(
            "Box layer",
            options=["Background", "Foreground (20% visible)"],
            key=layer_key,
            help="Foreground boxes are drawn over the points with highly transparent fill.",
        )

        col4, col5, col6 = st.columns(3)
        col4.selectbox(
            "Extreme values",
            options=["Hide outliers (1.5×IQR)", "Include outliers"],
            key=outliers_key,
            help="Choose whether points beyond the standard 1.5×IQR whiskers remain visible.",
        )
        col5.selectbox(
            "Value-axis scale",
            options=["Linear", "Log (positive values only)"],
            key=axis_scale_key,
            help="Use a log scale to compress large score ranges; non-positive values are transformed safely where supported.",
        )
        col6.selectbox(
            "Split boxes by",
            options=["None", "Cancer status", "Classification"],
            key=split_key,
            help="Splitting is available when the selected reference has the required annotations.",
        )

        col7, _, _ = st.columns(3)
        col7.selectbox(
            "Minimum samples per subgroup",
            options=[3, 5],
            key=min_group_key,
            help="Required in both subgroups before a rank-sum p-value is calculated.",
        )

    return selected_metric, metric_column


def render_minimum_boxplot_samples(
    *,
    key_prefix: str,
    container=None,
    database_name: str | None = None,
) -> int:
    """Render the primary row-size filter beside factor/group selectors."""
    host = container if container is not None else st
    configured_min_samples = database_defaults(database_name).get("min_samples_per_row")
    fixed_min_samples = configured_min_samples is not None
    default_min_samples = int(configured_min_samples) if fixed_min_samples else 3
    widget_key = f"{key_prefix}_min_row_n"
    database_key_suffix = database_id(database_name)
    if database_key_suffix:
        widget_key = f"{widget_key}::{database_key_suffix}"
    _initialize_widget_state(widget_key, default_min_samples)
    return int(host.number_input(
        "Min samples per row",
        min_value=1,
        max_value=500,
        step=1,
        key=widget_key,
        disabled=fixed_min_samples,
        help=(
            "Fixed at 1 for this reference collection because a plotted category "
            "may be represented by a single track."
            if fixed_min_samples
            else "Exclude plotted factor/group rows with fewer contributing samples. "
            "Counts are calculated before a cancer/classification split."
        ),
    ))


def render_reference_filters(
    *,
    key_prefix: str,
    container=None,
    default_min_peaks: int = 1000,
    default_min_samples: int = 1,
    min_peaks_key: str | None = None,
    min_samples_key: str | None = None,
    database_name: str | None = None,
) -> tuple[int, int]:
    """Render the shared database-track and annotation-replicate filters."""
    host = container if container is not None else st
    configured_min_samples = database_defaults(database_name).get(
        "min_samples_per_factor_label"
    )
    fixed_min_samples = configured_min_samples is not None
    if fixed_min_samples:
        default_min_samples = int(configured_min_samples)
    database_key_suffix = database_id(database_name)
    resolved_min_samples_key = min_samples_key or f"{key_prefix}_min_ref_samples"
    if database_key_suffix:
        resolved_min_samples_key = f"{resolved_min_samples_key}::{database_key_suffix}"
    resolved_min_peaks_key = min_peaks_key or f"{key_prefix}_min_db_peaks"
    _initialize_widget_state(resolved_min_peaks_key, int(default_min_peaks))
    _initialize_widget_state(resolved_min_samples_key, int(default_min_samples))
    peak_col, sample_col = host.columns(2)
    min_peaks = int(peak_col.number_input(
        "Filter: Min peaks in Database Track",
        min_value=0,
        step=100,
        key=resolved_min_peaks_key,
        help="Exclude reference tracks whose indexed peak count is below this value.",
    ))
    min_samples = int(sample_col.number_input(
        "Min samples per Factor/Label",
        min_value=1,
        max_value=500,
        step=1,
        key=resolved_min_samples_key,
        disabled=fixed_min_samples,
        help=(
            "Fixed at 1 for this reference collection because its labels may be "
            "represented by a single track."
            if fixed_min_samples
            else "Exclude reference factor/label groups represented by fewer tracks or samples."
        ),
    ))
    return min_peaks, min_samples


def render_sample_display_options(
    *,
    key_prefix: str,
    container=None,
    sample_names: list[str] | None = None,
    infer_label: str = "Infer Cohort / Group from Filename",
    infer_help: str | None = None,
    compact: bool = False,
) -> dict[str, object]:
    """Render filename-derived sample labels even before matrix ingestion."""
    host = container if container is not None else st
    auto_group_key = f"{key_prefix}_infer_cohort_check"
    label_mode_key = f"{key_prefix}_label_mode_choice"
    _initialize_widget_state(auto_group_key, False)
    _initialize_widget_state(label_mode_key, "Full Name")
    label_host, group_host = (
        host.columns([1.3, 1], gap="small", vertical_alignment="bottom") if compact else (host, host)
    )

    def render_auto_group():
        return group_host.checkbox(
            infer_label,
            key=auto_group_key,
            help=infer_help or (
                "Extract the first filename token as the cohort/group. If unchecked, "
                "a neutral 'All Samples' annotation is used."
            ),
        )

    if not compact:
        auto_group = render_auto_group()
    label_mode = label_host.selectbox(
        "Heatmap labels" if compact else "X-axis Sample Label Format",
        options=["Full Name", "Custom Delimited Positions"],
        key=label_mode_key,
        help="Choose whether heatmap axes show complete sample names or selected filename fields.",
    )
    if compact:
        auto_group = render_auto_group()

    custom_delim = "_"
    custom_indices = [0]
    if label_mode == "Custom Delimited Positions":
        delimiter_col, index_col = host.columns([1, 2])
        delimiter_key = f"{key_prefix}_delim_in"
        indices_key = f"{key_prefix}_idx_in"
        _initialize_widget_state(delimiter_key, "_")
        _initialize_widget_state(indices_key, "0, 1")
        custom_delim = delimiter_col.text_input(
            "Delimiter",
            max_chars=3,
            key=delimiter_key,
            help="Character separating filename segments, for example '_', '-', or '.'.",
        ) or "_"
        index_text = index_col.text_input(
            "Fields to keep" if compact else "Indices to Keep (comma-separated, 0-indexed)",
            key=indices_key,
            help="For example, use '0' for the first segment or '0, 1' for the first two.",
        )
        try:
            custom_indices = [int(value.strip()) for value in index_text.split(",") if value.strip()]
        except ValueError:
            custom_indices = [0]
        if not custom_indices:
            custom_indices = [0]

    st.session_state[f"{key_prefix}_saved_label_mode"] = label_mode
    st.session_state[f"{key_prefix}_saved_delim"] = custom_delim
    st.session_state[f"{key_prefix}_saved_indices"] = custom_indices
    st.session_state[f"{key_prefix}_saved_auto_group"] = auto_group

    preview_name = str(sample_names[0]) if sample_names else "Sample_1"
    clean_name = preview_name
    for suffix in (".narrowPeak", ".broadPeak", ".bed", ".csv", ".tsv", ".txt", ".gz"):
        clean_name = clean_name.replace(suffix, "")
    parts = clean_name.split(custom_delim) if custom_delim in clean_name else [clean_name]
    if label_mode == "Custom Delimited Positions":
        selected_parts = [parts[i] for i in custom_indices if -len(parts) <= i < len(parts)]
        display_label = custom_delim.join(selected_parts) if selected_parts else clean_name
    else:
        display_label = preview_name
    group_label = parts[0] if auto_group and parts else "All Samples"
    if not compact:
        host.caption(
            f"Preview for `{preview_name}`: X-axis label = **`{display_label}`** · "
            f"Top annotation = **`{group_label}`**"
        )
    elif label_mode == "Custom Delimited Positions":
        def shorten(value, limit):
            return value if len(value) <= limit else f"{value[:limit - 9]}…{value[-8:]}"

        host.caption(f"Preview: `{shorten(display_label, 32)}` · Group: `{shorten(group_label, 20)}`")
    return {
        "label_mode": label_mode,
        "delimiter": custom_delim,
        "indices": custom_indices,
        "auto_group": auto_group,
    }


def render_global_export() -> None:
    st.subheader("📦 Global Data Export")
    archive = st.session_state.get("download_archive", {})
    if any(assets.get("table") is not None for assets in archive.values()):
        bundle_key = "_peaksig_prepared_global_export"
        if st.button(
            "Prepare complete export bundle",
            key="prepare_complete_export_bundle",
            help="Creates tables and figure files only when requested.",
            width="stretch",
        ):
            zip_buf = io.BytesIO()
            with st.spinner("Preparing export bundle…"):
                with zipfile.ZipFile(zip_buf, "w") as zf:
                    for tab_name, assets in archive.items():
                        if assets.get("table") is not None:
                            zf.writestr(
                                f"PeakSig_{tab_name}_results.csv",
                                assets["table"].to_csv(index=False),
                            )
                        if assets.get("plot") is not None:
                            try:
                                exp_fig = copy.deepcopy(assets["plot"])
                                zf.writestr(
                                    f"PeakSig_{tab_name}_profile.svg",
                                    export_plotly_svg(exp_fig, width=1200, height=800),
                                )
                            except Exception as exc:
                                zf.writestr(f"ERROR_{tab_name}.txt", str(exc))
            st.session_state[bundle_key] = zip_buf.getvalue()
        if st.session_state.get(bundle_key):
            st.download_button(
                "📥 Download Complete Bundle (.ZIP)",
                data=st.session_state[bundle_key],
                file_name="PeakSig_Analysis_Bundle.zip",
                mime="application/zip",
                type="primary",
                width="stretch",
            )
    else:
        st.caption("No data cached yet.")


def render_plotly_figure_downloads(
    figure,
    *,
    file_stem: str,
    key_prefix: str,
    width: int = 1400,
    height: int = 800,
    container=None,
) -> None:
    """Lazily prepare and cache vector/raster downloads for a Plotly figure."""
    host = container if container is not None else st
    apply_black_plot_text(figure)
    cache_key = f"_peaksig_plotly_export::{key_prefix}"
    prepare_clicked = host.button(
        "Prepare figure downloads",
        key=f"_peaksig_transient_widget::{key_prefix}_prepare",
        help="Generate SVG and PNG files now. Interactive plotting itself does not launch the exporter.",
        width="stretch",
    )

    cached = st.session_state.get(cache_key)
    if prepare_clicked:
        try:
            with st.spinner("Preparing SVG and PNG files…"):
                figure_json = figure.to_json()
                fingerprint = hashlib.sha1(
                    f"{width}x{height}:".encode("utf-8") + figure_json.encode("utf-8")
                ).hexdigest()
                svg_bytes, png_bytes = export_plotly_download_pair(
                    figure,
                    width=width,
                    height=height,
                )
                cached = {
                    "fingerprint": fingerprint,
                    "svg": svg_bytes,
                    "png": png_bytes,
                }
                st.session_state[cache_key] = cached
        except Exception as exc:
            st.session_state.pop(cache_key, None)
            host.caption(f"Figure export is unavailable in this environment: {exc}")
            return
    elif cached is not None:
        try:
            current_fingerprint = hashlib.sha1(
                f"{width}x{height}:".encode("utf-8") + figure.to_json().encode("utf-8")
            ).hexdigest()
        except Exception:
            current_fingerprint = None
        if cached.get("fingerprint") != current_fingerprint:
            st.session_state.pop(cache_key, None)
            cached = None

    if cached is None:
        return

    svg_col, png_col = host.columns(2)
    svg_col.download_button(
        "Download figure (.SVG)",
        cached["svg"],
        f"{file_stem}.svg",
        "image/svg+xml",
        key=f"_peaksig_transient_widget::{key_prefix}_svg",
        width="stretch",
    )
    png_col.download_button(
        "Download figure (.PNG)",
        cached["png"],
        f"{file_stem}.png",
        "image/png",
        key=f"_peaksig_transient_widget::{key_prefix}_png",
        width="stretch",
    )


class _PersistedUpload(io.BytesIO):
    """Fresh file-like view of an upload cached outside widget state."""

    def __init__(self, data: bytes, name: str, mime_type: str = "") -> None:
        super().__init__(data)
        self.name = name
        self.type = mime_type
        self.size = len(data)


def persistent_file_uploader(
    label: str,
    *,
    key: str,
    accept_multiple_files: bool = False,
    show_restored_file_names: bool = True,
    **kwargs,
):
    """Render an uploader whose data survives workflow route changes.

    Streamlit intentionally forbids restoring a file-uploader widget through
    ``session_state``. Store only the immutable upload payload here and return
    a fresh in-memory file when a workflow is revisited.
    """
    upload_store = st.session_state.setdefault(WORKFLOW_UPLOAD_STORE_KEY, {})
    # Register empty uploaders too, so route snapshots never try to restore
    # Streamlit's read-only widget state.
    upload_store.setdefault(key, [])
    kwargs.setdefault(
        "help",
        "Upload the input file for this analysis. Accepted formats are listed beside the control.",
    )
    uploaded = st.file_uploader(
        label,
        key=key,
        accept_multiple_files=accept_multiple_files,
        **kwargs,
    )

    live_files = uploaded if accept_multiple_files else ([uploaded] if uploaded is not None else [])
    if live_files:
        accepted_types = kwargs.get("type") or []
        if isinstance(accepted_types, str):
            accepted_types = [accepted_types]
        bed_capable = bool(
            {str(value).lower().lstrip(".") for value in accepted_types}
            & {"bed", "narrowpeak", "broadpeak"}
        )
        stored_files = []
        for upload in live_files:
            payload = upload.getvalue()
            changed_count = 0
            lower_name = str(upload.name).lower()
            if bed_capable and not lower_name.endswith((".vcf", ".vcf.gz")):
                payload, changed_count = normalize_bed_chromosome_prefix(payload)
            stored_files.append({
                "name": upload.name,
                "type": getattr(upload, "type", "") or "",
                "data": payload,
                "chromosome_prefix_added": changed_count,
            })
            if changed_count:
                st.warning(
                    f"{upload.name}: PeakSig added the `chr` prefix to "
                    f"{changed_count:,} chromosome value(s) before analysis."
                )
        upload_store[key] = stored_files
        normalized_uploads = [
            _PersistedUpload(item["data"], item["name"], item.get("type", ""))
            for item in stored_files
        ]
        return normalized_uploads if accept_multiple_files else normalized_uploads[0]

    cached_files = upload_store.get(key, [])
    if not cached_files:
        return [] if accept_multiple_files else None

    restored = [
        _PersistedUpload(item["data"], item["name"], item.get("type", ""))
        for item in cached_files
    ]
    if show_restored_file_names:
        st.caption("Using previously loaded input: " + ", ".join(item.name for item in restored))
    else:
        count = len(restored)
        st.caption(f"Using {count:,} previously loaded {'file' if count == 1 else 'files'}.")
    for item in cached_files:
        changed_count = int(item.get("chromosome_prefix_added", 0) or 0)
        if changed_count:
            st.warning(
                f"{item['name']}: PeakSig added the `chr` prefix to "
                f"{changed_count:,} chromosome value(s) before analysis."
            )
    return restored if accept_multiple_files else restored[0]


def _is_route_state_key(route_key: str, state_key: str) -> bool:
    prefixes = WORKFLOW_STATE_PREFIXES.get(route_key, ())
    return any(state_key.startswith(prefix) for prefix in prefixes)


def _is_transient_widget_key(state_key: str) -> bool:
    """Return whether a key belongs to a trigger widget that cannot be restored."""
    lowered = state_key.lower()
    return (
        "formsubmitter" in lowered
        or "_btn" in lowered
        or lowered.startswith("btn_")
        or "_download_" in lowered
        or "_dl_" in lowered
        or lowered.startswith("dl_")
        or lowered.endswith("_run")
        or "_prepare_" in lowered
        or lowered.startswith("prepare_")
        or lowered.endswith("_prepare")
        or lowered.endswith("_download")
        or lowered.startswith("_peaksig_transient_widget::")
        or state_key in {"sl_fetch_gene", "t8_run_fisher", "t9_run_km"}
    )


def save_workflow_state(route_key: str) -> None:
    """Snapshot one workflow's owned state without copying large results."""
    if route_key not in WORKFLOW_STATE_PREFIXES:
        return

    upload_keys = set(st.session_state.get(WORKFLOW_UPLOAD_STORE_KEY, {}))
    snapshot = {
        state_key: st.session_state[state_key]
        for state_key in list(st.session_state)
        if _is_route_state_key(route_key, state_key)
        and state_key not in upload_keys
        and not _is_transient_widget_key(state_key)
    }
    state_store = st.session_state.setdefault(WORKFLOW_STATE_STORE_KEY, {})
    state_store[route_key] = snapshot


def restore_workflow_state(route_key: str) -> None:
    """Restore one workflow before its widgets are constructed."""
    state_store = st.session_state.get(WORKFLOW_STATE_STORE_KEY, {})
    if route_key not in WORKFLOW_STATE_PREFIXES:
        # The landing page has no stateful controls. Remove snapshots created
        # by older versions that included read-only button widget keys.
        state_store.pop(route_key, None)
        st.session_state[WORKFLOW_RESTORED_ROUTE_KEY] = route_key
        return

    if st.session_state.get(WORKFLOW_RESTORED_ROUTE_KEY) == route_key:
        return

    for state_key, value in state_store.get(route_key, {}).items():
        if not _is_transient_widget_key(state_key):
            st.session_state[state_key] = value
    st.session_state[WORKFLOW_RESTORED_ROUTE_KEY] = route_key


def _activate_route(route_key: str) -> None:
    current_route = st.session_state.get(WORKFLOW_ROUTE_KEY, "home")
    if current_route != route_key:
        save_workflow_state(current_route)
    st.session_state[WORKFLOW_ROUTE_KEY] = route_key


def activate_workflow_route(route_key: str) -> None:
    """Navigate to a known workflow from content outside the sidebar."""
    if route_key not in WORKFLOW_META:
        raise ValueError(f"Unknown PeakSig workflow route: {route_key}")
    _activate_route(route_key)


def is_hybrid_interface() -> bool:
    """Return the sole supported results-forward PeakSig interface."""
    return True


def _render_workflow_navigation(active_route: str) -> None:
    for group_name, routes in WORKFLOW_GROUPS:
        st.markdown(f"**{group_name.upper()}**")
        for route_key, route_label in routes:
            st.button(
                route_label,
                key=f"workflow_nav_{route_key}",
                type="primary" if route_key == active_route else "secondary",
                width="stretch",
                on_click=_activate_route,
                args=(route_key,),
            )


def render_workflow_sidebar() -> str:
    active_route = st.session_state.setdefault(WORKFLOW_ROUTE_KEY, "home")
    if active_route not in WORKFLOW_META:
        active_route = "home"
        st.session_state[WORKFLOW_ROUTE_KEY] = active_route

    with st.sidebar:
        st.image(str(PEAKSIG_LOGO), width=230)
        st.button(
            "Workflow Guide",
            key="workflow_nav_home",
            type="primary" if active_route == "home" else "secondary",
            width="stretch",
            on_click=_activate_route,
            args=("home",),
        )
        _render_workflow_navigation(active_route)

        st.divider()
        st.caption(COOKIE_NOTICE)
        st.button(
            "PeakSig privacy & data retention",
            key="workflow_nav_privacy",
            type="tertiary",
            on_click=_activate_route,
            args=("info_help",),
        )
        if not is_hybrid_interface():
            with st.expander("Export all cached results", expanded=False):
                render_global_export()
        st.warning("All PeakSig reference databases are indexed on human hg38.", icon="⚠️")

    return active_route


def render_workflow_header(route_key: str) -> None:
    if route_key == "home":
        return
    meta = WORKFLOW_META[route_key]
    st.html(
        f"""
        <header class="peaksig-page-header">
            <h1 class="peaksig-page-heading">{escape(meta['title'])}</h1>
            <p class="peaksig-page-description">{escape(meta['description'])}</p>
        </header>
        """,
    )
