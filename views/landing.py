"""Interactive workflow chooser shown when PeakSig opens."""

import base64
from dataclasses import dataclass

import streamlit as st

from peaksig.ui_shell import activate_workflow_route


@dataclass(frozen=True)
class WorkflowTile:
    route: str
    tag: str
    title: str
    description: str


TILE_ICON_SVGS = {
    "region_enrichment": """<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 84 84'><path d='M13 18h42M22 35h48M10 52h34' fill='none' stroke='#3b82c4' stroke-width='4' stroke-linecap='round'/><path d='M18 68c11-14 21 10 34-7 8-11 16-4 22-16' fill='none' stroke='#2f8b72' stroke-width='4' stroke-linecap='round'/><path d='M22 35h48' fill='none' stroke='#ef3f43' stroke-width='4' stroke-linecap='round'/></svg>""",
    "gene_centric": """<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 84 84'><g fill='#27679d' font-family='Arial,sans-serif' font-size='13' font-weight='700'><text x='10' y='20'>ASCL1</text><text x='10' y='40'>INSM1</text><text x='10' y='60'>CHGA</text></g><path d='M10 72h62' fill='none' stroke='#ef3f43' stroke-width='4' stroke-linecap='round'/></svg>""",
    "single_locus": """<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 84 84'><path d='M10 48h64' fill='none' stroke='#8a98a8' stroke-width='3'/><rect x='31' y='37' width='17' height='22' rx='3' fill='#ef3f43' opacity='.8'/><circle cx='50' cy='31' r='18' fill='none' stroke='#3b82c4' stroke-width='5'/><path d='M63 44l14 14' fill='none' stroke='#3b82c4' stroke-width='5' stroke-linecap='round'/></svg>""",
    "multi_sample": """<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 84 84'><g fill='#2f8b72'><rect x='8' y='8' width='20' height='20' rx='3' opacity='.25'/><rect x='32' y='8' width='20' height='20' rx='3' opacity='.9'/><rect x='56' y='8' width='20' height='20' rx='3' opacity='.25'/><rect x='8' y='32' width='20' height='20' rx='3' opacity='.9'/><rect x='32' y='32' width='20' height='20' rx='3' opacity='.9'/><rect x='56' y='32' width='20' height='20' rx='3' opacity='.25'/><rect x='8' y='56' width='20' height='20' rx='3' opacity='.25'/><rect x='32' y='56' width='20' height='20' rx='3' opacity='.25'/><rect x='56' y='56' width='20' height='20' rx='3' opacity='.9'/></g></svg>""",
    "pseudobulk": """<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 84 84'><defs><linearGradient id='g' x1='0' x2='1' y1='0' y2='1'><stop stop-color='#eaf4fb'/><stop offset='.5' stop-color='#73b7e3'/><stop offset='1' stop-color='#205b86'/></linearGradient></defs><rect x='10' y='10' width='14' height='58' fill='url(#g)'/><rect x='29' y='10' width='14' height='58' fill='url(#g)' opacity='.75'/><rect x='48' y='10' width='14' height='58' fill='url(#g)' opacity='.55'/><path d='M8 73c13-16 25 4 38-13 10-13 19-5 28-24' fill='none' stroke='#ef3f43' stroke-width='4' stroke-linecap='round'/></svg>""",
    "gwas": """<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 84 84'><path d='M8 72h68M32 8v66' fill='none' stroke='#d9cce5' stroke-width='2'/><g fill='#7a5ba7'><circle cx='14' cy='20' r='5'/><circle cx='35' cy='37' r='5'/><circle cx='64' cy='18' r='5'/><circle cx='20' cy='57' r='5'/><circle cx='57' cy='62' r='5'/></g><path d='M39 64l13-17 18 7' fill='none' stroke='#ef3f43' stroke-width='4' stroke-linecap='round' stroke-linejoin='round'/></svg>""",
    "liftover": """<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 84 84'><g font-family='Arial,sans-serif' font-size='14' font-weight='700'><text x='8' y='23' fill='#526171'>hg19</text><text x='8' y='74' fill='#27679d'>hg38</text></g><path d='M9 44h48' fill='none' stroke='#3b82c4' stroke-width='4'/><path d='M57 34l18 10-18 10z' fill='#3b82c4'/></svg>""",
    "rsid_converter": """<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 84 84'><text x='8' y='29' fill='#7a5ba7' font-family='Arial,sans-serif' font-size='18' font-weight='700'>rsID</text><path d='M9 44h48' fill='none' stroke='#3b82c4' stroke-width='4'/><path d='M57 34l18 10-18 10z' fill='#3b82c4'/><path d='M12 63h58M22 57v12M44 57v12M64 57v12' fill='none' stroke='#2f8b72' stroke-width='3' stroke-linecap='round'/></svg>""",
    "tcga": """<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 84 84'><path d='M8 68l17-21 15 9 20-38 16 15' fill='none' stroke='#3b82c4' stroke-width='4' stroke-linecap='round' stroke-linejoin='round'/><circle cx='60' cy='18' r='6' fill='#ef3f43'/></svg>""",
}


def _tile_icon_css() -> str:
    rules = []
    for route, svg in TILE_ICON_SVGS.items():
        prefix = "landing_utility" if route in {"liftover", "rsid_converter", "tcga"} else "landing_tile"
        encoded = base64.b64encode(svg.encode("utf-8")).decode("ascii")
        rules.append(
            f'.st-key-{prefix}_{route} button::before '
            f'{{background-image:url("data:image/svg+xml;base64,{encoded}");}}'
        )
    return "\n".join(rules)


ANALYSIS_TILES = (
    WorkflowTile("region_enrichment", "ONE OR MORE REGION SETS", "Reference Enrichment", "Which factors, tissues or cell types overlap my regions?"),
    WorkflowTile("gene_centric", "GENE LIST", "Gene-Centric Enrichment", "Which epigenetic programs occur near my genes?"),
    WorkflowTile("single_locus", "ONE COORDINATE", "Locus Explorer", "What binds or is active at this coordinate?"),
    WorkflowTile("multi_sample", "MULTIPLE BED FILES", "Pattern Enrichment", "Which shared binary peak patterns occur across samples?"),
    WorkflowTile("pseudobulk", "QUANTITATIVE MATRIX", "[Pseudo]bulk Profiling", "Which graded accessibility profiles define my groups?"),
    WorkflowTile("gwas", "LOCI · SNPs · GWAS", "Epigenetic Context Explorer", "Which loci are target-specific—and which TFs co-localize?"),
)

UTILITY_TILES = (
    WorkflowTile("liftover", "GENOMIC COORDINATES", "Genome Build Conversion", "Convert BED coordinates between supported genome builds."),
    WorkflowTile("rsid_converter", "dbSNP IDENTIFIERS", "rsID to BED Conversion", "Map rsIDs to expanded human hg38 BED intervals."),
    WorkflowTile("tcga", "GENE EXPRESSION", "TCGA Expression Explorer", "Explore tumor expression and survival associations."),
)


def _render_styles() -> None:
    styles = """
        <style>
        .st-key-landing_notices,
        .st-key-landing_intro,
        .peaksig-landing-hero,
        .peaksig-section-label,
        .st-key-landing_analysis_grid,
        .st-key-landing_utility_grid { max-width:1140px; }
        .st-key-landing_analysis_grid,
        .st-key-landing_utility_grid { container-type:inline-size; gap:.6rem !important; }
        .peaksig-landing-hero {
          margin:.25rem 0 .35rem; padding-left:1rem; border-left:.42rem solid #f43f4b;
        }
        .peaksig-landing-hero h1 { margin:0; color:#111827; font-size:clamp(1.8rem,3vw,2.75rem); line-height:1.05; }
        .peaksig-landing-hero p { margin:.28rem 0 0; color:#596579; font-size:1.05rem; font-weight:600; }
        .peaksig-section-label {
          display:flex; align-items:center; gap:.8rem; margin:.7rem 0 .2rem; color:#22679b;
          font-size:.78rem; font-weight:800; letter-spacing:.15em;
        }
        .peaksig-section-label::after { content:""; height:1px; flex:1; background:#c9dfed; }

        [class*="st-key-landing_tile_"] button,
        [class*="st-key-landing_utility_"] button {
          --tile-accent:#3b88c8; --tile-border:#b8daed; --tile-tag:#eaf5fc; --tile-icon:#f0f7fc;
          position:relative; display:block; width:100%; min-height:8.25rem;
          padding:.65rem 1rem .7rem 1.15rem; overflow:hidden;
          border:1px solid var(--tile-border); border-radius:1rem;
          border-left:.48rem solid var(--tile-accent); background:#fff;
          box-shadow:0 .28rem .8rem rgba(30,67,94,.08); color:#111827;
          text-align:left; white-space:normal;
          transition:transform .16s ease, box-shadow .16s ease, border-color .16s ease;
        }
        [class*="st-key-landing_tile_"] button:hover,
        [class*="st-key-landing_utility_"] button:hover {
          transform:translateY(-4px) scale(1.018); border-color:var(--tile-accent);
          background:#fff; box-shadow:0 .7rem 1.5rem rgba(30,67,94,.18); color:#111827;
        }
        [class*="st-key-landing_tile_"] button:focus-visible,
        [class*="st-key-landing_utility_"] button:focus-visible {
          outline:3px solid rgba(62,138,202,.30); outline-offset:3px;
        }
        [class*="st-key-landing_tile_"] button::after,
        [class*="st-key-landing_utility_"] button::after {
          content:"→"; position:absolute; right:.85rem; bottom:.55rem;
          color:var(--tile-accent); font-size:1.45rem; font-weight:800;
        }
        [class*="st-key-landing_tile_"] button::before,
        [class*="st-key-landing_utility_"] button::before {
          content:""; position:absolute; left:1rem; top:2.5rem; width:3.85rem; height:3.85rem;
          border-radius:.85rem; background-color:var(--tile-icon); background-repeat:no-repeat;
          background-position:center; background-size:3.15rem 3.15rem;
        }
        [class*="st-key-landing_tile_"] button p,
        [class*="st-key-landing_utility_"] button p { margin:0; line-height:1.28; }
        [class*="st-key-landing_tile_"] button [data-testid="stMarkdownContainer"],
        [class*="st-key-landing_utility_"] button [data-testid="stMarkdownContainer"] {
          width:100%; overflow:visible !important; white-space:normal !important; text-overflow:clip !important;
        }
        [class*="st-key-landing_tile_"] button p:first-child,
        [class*="st-key-landing_utility_"] button p:first-child {
          display:inline-block; margin-bottom:.55rem; padding:.23rem .68rem;
          border-radius:999px; background:var(--tile-tag); color:var(--tile-accent);
          font-size:.72rem; font-weight:800; letter-spacing:.08em;
        }
        [class*="st-key-landing_tile_"] button p:nth-child(2),
        [class*="st-key-landing_utility_"] button p:nth-child(2) {
          display:block !important; margin:0 0 .32rem 4.65rem; color:#111827; font-size:1.12rem; line-height:1.15;
          white-space:normal !important;
        }
        [class*="st-key-landing_tile_"] button p:nth-child(3),
        [class*="st-key-landing_utility_"] button p:nth-child(3) {
          display:block !important; margin:0 1.05rem 0 4.65rem;
          color:#536175; font-size:.82rem; font-weight:600;
          white-space:normal !important;
        }
        .st-key-landing_tile_multi_sample button,
        .st-key-landing_tile_pseudobulk button {
          --tile-accent:#2f947a; --tile-border:#b8dfd4; --tile-tag:#e8f6f2; --tile-icon:#eff9f6;
        }
        .st-key-landing_tile_gwas button {
          --tile-accent:#8154a6; --tile-border:#dac9e7; --tile-tag:#f4edf9; --tile-icon:#faf6fc;
        }
        [class*="st-key-landing_utility_"] button {
          --tile-accent:#64748b; --tile-border:#cbd5e1; --tile-tag:#f1f5f9; --tile-icon:#f1f5f9;
          min-height:7.25rem;
        }
        [class*="st-key-landing_utility_"] button::before { top:2.35rem; width:3.35rem; height:3.35rem; background-size:2.7rem; }
        [class*="st-key-landing_utility_"] button p:nth-child(2),
        [class*="st-key-landing_utility_"] button p:nth-child(3) { margin-left:4.15rem; }

        __TILE_ICON_CSS__
        @media (max-width:760px) {
          .st-key-landing_notices [data-testid="stHorizontalBlock"] { flex-wrap:wrap; }
          .st-key-landing_notices [data-testid="stColumn"] { flex:1 1 100% !important; width:100% !important; }
        }
        @container (max-width:830px) {
          .st-key-landing_analysis_grid [data-testid="stHorizontalBlock"],
          .st-key-landing_utility_grid [data-testid="stHorizontalBlock"] { flex-wrap:wrap; gap:.6rem 1.25rem; }
          .st-key-landing_analysis_grid [data-testid="stColumn"],
          .st-key-landing_utility_grid [data-testid="stColumn"] {
            flex:0 0 calc(50% - .625rem) !important; width:calc(50% - .625rem) !important; min-width:0;
          }
        }
        @container (max-width:565px) {
          .st-key-landing_analysis_grid [data-testid="stColumn"],
          .st-key-landing_utility_grid [data-testid="stColumn"] {
            flex:0 0 100% !important; width:100% !important;
          }
        }
        @media (prefers-reduced-motion:reduce) {
          [class*="st-key-landing_tile_"] button,
          [class*="st-key-landing_utility_"] button { transition:none; }
          [class*="st-key-landing_tile_"] button:hover,
          [class*="st-key-landing_utility_"] button:hover { transform:none; }
        }
        </style>
        """
    st.markdown(
        styles.replace("__TILE_ICON_CSS__", _tile_icon_css()),
        unsafe_allow_html=True,
    )


def _render_tile(tile: WorkflowTile, *, utility: bool = False) -> None:
    prefix = "landing_utility" if utility else "landing_tile"
    st.button(
        f"{tile.tag}\n\n**{tile.title}**\n\n{tile.description}",
        key=f"{prefix}_{tile.route}",
        width="stretch",
        on_click=activate_workflow_route,
        args=(tile.route,),
    )


def _render_grid(tiles: tuple[WorkflowTile, ...], columns: int, *, utility: bool = False) -> None:
    for start in range(0, len(tiles), columns):
        row_tiles = tiles[start : start + columns]
        row = st.columns(columns, gap="medium")
        for host, tile in zip(row, row_tiles):
            with host:
                _render_tile(tile, utility=utility)


def render_landing(tab_container, show_header: bool = True) -> None:
    """Render a responsive, clickable input-to-workflow decision guide."""
    with tab_container:
        _render_styles()

        with st.container(key="landing_notices"):
            access_notice, genome_notice = st.columns(2)
            access_notice.success("This webserver is free and open to all users and does not require a login.")
            genome_notice.warning("All PeakSig reference databases are indexed on human hg38.")

        with st.container(key="landing_intro"):
            st.markdown(
                "**PeakSig helps you interpret genomic regions.** Compare regions from your "
                "experiment or a published study with reference maps to find which transcription "
                "factors, histone marks, tissues, or cell types are enriched in those regions."
            )

        st.markdown(
            """
            <div class="peaksig-landing-hero">
              <h1>Which PeakSig workflow should I use?</h1>
              <p>Start with the data you have. Each page answers a different regulatory question.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="peaksig-section-label">ANALYSIS WORKFLOWS</div>', unsafe_allow_html=True)
        with st.container(key="landing_analysis_grid"):
            _render_grid(ANALYSIS_TILES, 3)

        st.markdown('<div class="peaksig-section-label">UTILITIES &amp; DATA</div>', unsafe_allow_html=True)
        with st.container(key="landing_utility_grid"):
            _render_grid(UTILITY_TILES, 3, utility=True)

        st.warning(
            "Tutorials, example inputs, figure explanations and manuals can be found on the "
            "Manual & tutorials page."
        )
        st.markdown(
            "**License:** PeakSig website content is licensed under "
            "[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)"
        )
