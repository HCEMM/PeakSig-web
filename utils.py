# =========================================================================
# --- BACKEND EXECUTION, CALCULATION, AND MINING FUNCTIONS ---
# =========================================================================
import os
import io
from io import StringIO
import re
import tempfile
import subprocess
import gc

# Numba/UMAP can fail during Streamlit reruns and AppTest execution when the
# imported module has no cache locator or the user's cache directory is not
# writable. Keep generated JIT artifacts isolated from application data.
os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(tempfile.gettempdir(), "peaksig-numba-cache"))

import numpy as np
import pandas as pd
import streamlit as st

from scipy.spatial.distance import pdist
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import umap
from statsmodels.stats.multitest import multipletests
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from config import genome_resource_path
from peaksig.engine import PeakSigEngine

try:
    import pyranges as pr
except ImportError:
    pass


@st.cache_data(show_spinner=False, ttl=300)
def load_database_mapping(map_path: str) -> pd.DataFrame:
    """
    Reads database metadata CSV/TSV safely, preserves all columns, and applies global blacklist.
    If cleaned Cistrome metadata without track_id is passed, automatically joins the required
    track identifiers from the index mapping file.
    """
    if not os.path.exists(map_path):
        raise FileNotFoundError(f"Mapping file not found at: {map_path}")

    try:
        df = pd.read_csv(map_path, sep=None, engine="python")
    except Exception:
        df = pd.read_csv(map_path, sep=",")

    # Strip whitespace from headers
    df.columns = df.columns.astype(str).str.strip()

    # Registry-backed mappings deliberately separate descriptive metadata from
    # user-facing grouping annotations. Existing workflows consume one merged
    # frame, so supplement ``*.metadata.csv`` with columns present only in the
    # matching ``*.annotation.csv``. The merge is performed lazily and cached.
    if map_path.endswith(".metadata.csv"):
        annotation_path = map_path[: -len(".metadata.csv")] + ".annotation.csv"
        if os.path.exists(annotation_path):
            try:
                annotation_df = pd.read_csv(annotation_path, sep=None, engine="python")
            except Exception:
                annotation_df = pd.read_csv(annotation_path, sep=",")
            annotation_df.columns = annotation_df.columns.astype(str).str.strip()

            for frame in (df, annotation_df):
                if "track_id" in frame.columns:
                    frame["track_id"] = pd.to_numeric(frame["track_id"], errors="coerce")
                if "track_name" in frame.columns:
                    frame["track_name"] = (
                        frame["track_name"]
                        .astype(str)
                        .str.strip()
                        .str.replace(r"\.bed.*$", "", regex=True)
                    )

            join_columns = [
                column
                for column in ("track_id", "track_name")
                if column in df.columns and column in annotation_df.columns
            ]
            annotation_columns = [
                column
                for column in annotation_df.columns
                if column not in df.columns and column not in join_columns
            ]
            if join_columns and annotation_columns:
                supplement = annotation_df[join_columns + annotation_columns].drop_duplicates(
                    subset=join_columns,
                    keep="first",
                )
                df = df.merge(supplement, on=join_columns, how="left")

    # --- AUTO-MERGE TRACK IDS IF CLEANED METADATA IS LOADED ---
    if "track_id" not in df.columns:
        dir_name = os.path.dirname(map_path)
        base_name = os.path.basename(map_path)

        map_counterpart = None
        if "chrmacc" in base_name:
            map_counterpart = os.path.join(dir_name, "cistrome_chrmacc_mapping.csv")
        elif "tf" in base_name.lower() or "tranfac" in base_name.lower():
            map_counterpart = os.path.join(dir_name, "cistrome_tranfac_mapping.csv")
        elif "histone" in base_name:
            map_counterpart = os.path.join(dir_name, "cistrome_histone_mapping.csv")

        if map_counterpart and os.path.exists(map_counterpart):
            try:
                df_map = pd.read_csv(map_counterpart)
                df_map.columns = df_map.columns.astype(str).str.strip()

                # Cleaned Cistrome labels describe the sample/cell context,
                # represented by Ontology in the track-level mapping. Factor is
                # the assayed TF or histone mark and must remain an independent
                # grouping field.
                clean_key = "cistrome_label" if "cistrome_label" in df.columns else df.columns[0]
                if clean_key == "cistrome_label" and "Ontology" in df_map.columns:
                    map_key = "Ontology"
                elif "cistrome_label" in df_map.columns:
                    map_key = "cistrome_label"
                else:
                    raise ValueError(
                        f"Cistrome mapping {map_counterpart} has no Ontology or cistrome_label column"
                    )

                df = df_map.merge(df, left_on=map_key, right_on=clean_key, how="left")
            except Exception as exc:
                raise ValueError(
                    f"Failed to join cleaned Cistrome metadata with {map_counterpart}: {exc}"
                ) from exc

    if "track_id" in df.columns:
        df["track_id"] = pd.to_numeric(df["track_id"], errors="coerce")

    if "track_name" in df.columns:
        df["track_name"] = (
            df["track_name"]
            .astype(str)
            .str.strip()
            .str.replace(r"\.bed.*$", "", regex=True)
        )

    # Global blacklist filter
    gsm_blacklist = [
        "GSM3579032", "GSM3579033", "GSM3579035", "GSM3579038",
        "GSM3579045", "GSM3579046", "GSM3579047"
    ]
    if "track_name" in df.columns:
        blacklist_pattern = "|".join(gsm_blacklist)
        df = df[~df["track_name"].str.contains(blacklist_pattern, case=False, na=False)]

    return df


def run_peaksig(db_path: str, bed_bytes: bytes, pbar=None) -> pd.DataFrame:
    """Compatibility wrapper around the centralized Rust engine adapter."""
    if pbar:
        pbar.progress(20, text="Validating BED input...")
    if pbar:
        pbar.progress(40, text="Executing Rust backend engine...")
    result = PeakSigEngine().enrichment(db_path, bed_bytes)
    if pbar:
        pbar.progress(90, text="Parsing and validating results...")
    return result.table


def add_fdr_qvalues(df: pd.DataFrame, pval_col: str = 'fisher_pvalue') -> pd.DataFrame:
    if pval_col in df.columns and not df[pval_col].dropna().empty:
        valid_mask = df[pval_col].notna()
        _, q_vals, _, _ = multipletests(df.loc[valid_mask, pval_col], method='fdr_bh')
        df.loc[valid_mask, 'FDR_qval'] = q_vals
        df['FDR_qval'] = df['FDR_qval'].fillna(1.0)
    else:
        df['FDR_qval'] = 1.0
    return df


def _normalized_track_join_key(series: pd.Series) -> pd.Series:
    """Normalize track labels, preferring stable GEO accessions when present."""
    values = series.astype("string").str.strip()
    accessions = values.str.extract(r"(?i)(GSM\d+)", expand=False).str.upper()
    fallback = values.str.replace(
        r"(?i)(\.bed|\.narrowPeak|\.broadPeak|\.gz|\.se|\.pe).*$",
        "",
        regex=True,
    )
    return accessions.fillna(fallback)


def merge_track_metadata(results: pd.DataFrame, metadata: pd.DataFrame) -> pd.DataFrame:
    """Left-join track metadata using only identifiers present in both tables.

    Some legacy cleaned Cistrome files contain label-level annotations but no
    track identifier. Those rows cannot be mapped safely to individual engine
    tracks, so the enrichment table is returned unchanged and marked through
    ``DataFrame.attrs`` instead of guessing a biologically incorrect join.
    """
    result = results.copy()
    meta = metadata.copy()
    # The combined Cistrome mapping stores source-database identifiers, while
    # each BEDXP2 collection has its own local integer track IDs. GEO accession
    # in track_name is therefore the authoritative cross-collection key.
    if "track_name" in result.columns and "track_name" in meta.columns:
        result["_track_join_key"] = _normalized_track_join_key(result["track_name"])
        meta["_track_join_key"] = _normalized_track_join_key(meta["track_name"])
        metadata_columns = [
            column for column in meta.columns
            if column not in {"track_id", "track_name", "_track_join_key"}
            and column not in result.columns
        ]
        if not metadata_columns:
            result = result.drop(columns="_track_join_key")
            result.attrs["peaksig_metadata_join"] = "track_name"
            return result
        merged = result.merge(
            meta[["_track_join_key", *metadata_columns]].drop_duplicates("_track_join_key"),
            on="_track_join_key",
            how="left",
        ).drop(columns="_track_join_key")
        merged.attrs["peaksig_metadata_join"] = "track_name"
        return merged

    if "track_id" in result.columns and "track_id" in meta.columns:
        result["track_id"] = pd.to_numeric(result["track_id"], errors="coerce")
        meta["track_id"] = pd.to_numeric(meta["track_id"], errors="coerce")
        keys = ["track_id"]
        metadata_columns = [
            column for column in meta.columns
            if column not in result.columns and column not in keys
        ]
        if not metadata_columns:
            result.attrs["peaksig_metadata_join"] = "track_id"
            return result
        merged = result.merge(
            meta[[*keys, *metadata_columns]].drop_duplicates(subset=keys),
            on=keys,
            how="left",
        )
        merged.attrs["peaksig_metadata_join"] = "track_id"
        return merged

    result.attrs["peaksig_metadata_join"] = "unavailable"
    return result


ENRICHMENT_OUTPUT_COLUMNS = (
    # Analysis context
    "Input_or_Group", "Input_BED", "Query_Name", "Cluster_ID", "Cluster", "Category",
    # Reference identity
    "Reference_Database", "track_id", "track_name", "display_name", "Factor",
    # Overlap counts
    "query_peaks_total", "track_bins_total", "track_peaks_total",
    "exact_overlap_query_peaks", "Observed Hits", "global_overlap", "Overlap_Ratio",
    # PeakSig/statistical scores
    "giggle_score", "global_jaccard", "local_jaccard", "odds_ratio", "OR", "Log2OR",
    "fisher_pvalue", "Pval", "FDR_qval", "MinusLog10Pval",
)


def build_enrichment_output(
    results: pd.DataFrame,
    *,
    metadata: pd.DataFrame | None = None,
    reference_database: str | None = None,
) -> pd.DataFrame:
    """Build the uniform, fully annotated PeakSig enrichment export table.

    PeakSig analysis/context columns are placed first in a stable order. Every
    remaining metadata and annotation column follows in its source order.
    Existing analysis columns are never overwritten by mapping-table values.
    """
    output = results.copy()
    output = output.loc[:, ~output.columns.duplicated()].copy()
    if metadata is not None and not metadata.empty:
        output = merge_track_metadata(output, metadata)
    if reference_database:
        if "Reference_Database" in output.columns:
            output["Reference_Database"] = str(reference_database)
        else:
            output.insert(0, "Reference_Database", str(reference_database))
    ordered = [column for column in ENRICHMENT_OUTPUT_COLUMNS if column in output.columns]
    remaining = [column for column in output.columns if column not in ordered]
    return output.loc[:, [*ordered, *remaining]]


ENRICHMENT_DISPLAY_COLUMNS = (
    "Reference_Database", "track_name", "display_name", "Factor", "Observed Hits",
    "track_bins_total", "track_peaks_total", "giggle_score", "odds_ratio", "Log2OR",
    "fisher_pvalue", "FDR_qval", "level_1_system", "level_2_system", "level_3_system",
    "Ontology", "Organ", "broad_organ", "classification", "cancer",
)


def build_enrichment_display_table(
    results: pd.DataFrame,
    *,
    grouping_column: str | None = None,
    grouping_label: str | None = None,
) -> pd.DataFrame:
    """Return a compact, reference-style enrichment table for on-page display."""
    display = results.loc[:, ~results.columns.duplicated()].copy()
    if "Observed Hits" not in display.columns and "exact_overlap_query_peaks" in display.columns:
        display["Observed Hits"] = display["exact_overlap_query_peaks"]
    if "odds_ratio" not in display.columns and "OR" in display.columns:
        display["odds_ratio"] = display["OR"]
    if "fisher_pvalue" not in display.columns and "Pval" in display.columns:
        display["fisher_pvalue"] = display["Pval"]

    first_column = None
    if grouping_column and grouping_column in display.columns:
        first_column = grouping_label or grouping_column
        if first_column != grouping_column:
            display[first_column] = display[grouping_column]

    ordered = []
    if first_column:
        ordered.append(first_column)
    ordered.extend(
        column
        for column in ENRICHMENT_DISPLAY_COLUMNS
        if column in display.columns and column not in ordered
    )
    return display.loc[:, ordered]


def enrichment_display_formatters(table: pd.DataFrame) -> dict[str, str]:
    """Formatting map shared by all displayed enrichment tables."""
    candidates = {
        "giggle_score": "{:,.1f}",
        "odds_ratio": "{:.4f}",
        "Log2OR": "{:.4f}",
        "fisher_pvalue": "{:.2e}",
        "FDR_qval": "{:.2e}",
    }
    return {column: formatter for column, formatter in candidates.items() if column in table.columns}


def run_differential_analysis(db_path: str, bytes_a: bytes, bytes_b: bytes, overlap_thresh: float, pbar=None):
    with tempfile.TemporaryDirectory() as tmp_dir:
        pa_temp = os.path.join(tmp_dir, "t2_a.bed")
        pb_temp = os.path.join(tmp_dir, "t2_b.bed")
        ua_temp = os.path.join(tmp_dir, "ua.bed")
        ub_temp = os.path.join(tmp_dir, "ub.bed")

        if pbar: pbar.progress(5, text="Writing temporary files...")
        with open(pa_temp, "wb") as f: f.write(bytes_a)
        with open(pb_temp, "wb") as f: f.write(bytes_b)

        if pbar: pbar.progress(15, text="Isolating unique peaks (Bedtools)...")
        with open(ua_temp, "w") as out_a:
            subprocess.run(["bedtools", "intersect", "-a", pa_temp, "-b", pb_temp, "-v", "-f", str(overlap_thresh)], stdout=out_a, check=True)
        with open(ub_temp, "w") as out_b:
            subprocess.run(["bedtools", "intersect", "-a", pb_temp, "-b", pa_temp, "-v", "-f", str(overlap_thresh)], stdout=out_b, check=True)

        if pbar: pbar.progress(40, text="Scoring Unique Sample A...")
        binary = str(PeakSigEngine().config.binary)
        rua = subprocess.run([binary, db_path, ua_temp], capture_output=True, text=True, check=True)

        if pbar: pbar.progress(70, text="Scoring Unique Sample B...")
        rub = subprocess.run([binary, db_path, ub_temp], capture_output=True, text=True, check=True)

        return pd.read_csv(StringIO(rua.stdout), sep='\t'), pd.read_csv(StringIO(rub.stdout), sep='\t')


def clean_gene_list(input_text: str):
    raw_tokens = re.split(r'[\s,;\n\t\r]+', input_text.strip())
    genes = [g.strip('"\'').upper() for g in raw_tokens if g.strip('"\'')]
    return sorted(list(set([g for g in genes if any(c.isalnum() for c in g)])))


def build_consensus_matrix_from_bytes(uploaded_files) -> pd.DataFrame:
    gr_list, sample_names = [], []
    for f in uploaded_files:
        sample_name = os.path.splitext(f.name)[0]
        sample_names.append(sample_name)
        content = f.getvalue().decode('utf-8', errors='replace')
        df_bed = pd.read_csv(io.StringIO(content), sep=r'\s+', header=None, comment='#', usecols=[0, 1, 2], names=['Chromosome', 'Start', 'End'])
        df_bed['Start'] = pd.to_numeric(df_bed['Start'], errors='coerce')
        df_bed['End'] = pd.to_numeric(df_bed['End'], errors='coerce')
        df_bed = df_bed.dropna(subset=['Chromosome', 'Start', 'End'])
        df_bed['Start'] = df_bed['Start'].astype(int)
        df_bed['End'] = df_bed['End'].astype(int)
        gr = pr.PyRanges(df_bed)
        gr.sample_name = sample_name
        gr_list.append(gr)

    combined = pr.concat(gr_list)
    consensus = combined.merge()
    consensus_ids = (consensus.df['Chromosome'].astype(str) + ":" + consensus.df['Start'].astype(str) + "-" + consensus.df['End'].astype(str))

    matrix = np.zeros((len(consensus), len(uploaded_files)), dtype=np.int8)
    consensus_index_map = pd.Series(np.arange(len(consensus_ids)), index=consensus_ids)

    for j, sample_name in enumerate(sample_names):
        overlaps = consensus.overlap(gr_list[j])
        overlap_ids = (overlaps.df['Chromosome'].astype(str) + ":" + overlaps.df['Start'].astype(str) + "-" + overlaps.df['End'].astype(str))
        valid_indices = consensus_index_map[overlap_ids].dropna().values.astype(int)
        matrix[valid_indices, j] = 1

    del gr_list, combined, consensus
    gc.collect()
    return pd.DataFrame(matrix, index=consensus_ids, columns=sample_names)


def format_sample_id(name: str, mode: str = "Full Name", custom_delim: str = "_", part_indices: list = None) -> str:
    if mode == "Full Name":
        return str(name)
    tokens = re.split(r'[-_]', str(name))
    if mode == "First & Last Segment":
        if len(tokens) >= 2:
            return f"{tokens[0]}_{tokens[-1]}"
        return str(name)
    elif mode == "First Segment Only (Prefix)":
        return tokens[0] if tokens else str(name)
    elif mode == "Last Segment Only (Suffix)":
        return tokens[-1] if tokens else str(name)
    elif mode == "Custom Delimited Indices" and part_indices:
        delim = custom_delim if custom_delim else "_"
        custom_tokens = str(name).split(delim)
        selected = [custom_tokens[i] for i in part_indices if 0 <= i < len(custom_tokens)]
        return "_".join(selected) if selected else str(name)
    return str(name)


@st.cache_resource(show_spinner=False)
def get_gtf_gene_index(gtf_path: str | None = None):
    if gtf_path is None:
        try:
            compact_path = genome_resource_path("gene_index")
        except (KeyError, OSError):
            compact_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "databases",
                "gencode.v49.genes.tsv",
            )
        if os.path.exists(compact_path):
            compact = pd.read_csv(compact_path, sep="\t")
            required = {"chrom", "start", "end", "strand", "gene_symbol"}
            if required.issubset(compact.columns):
                compact = compact.dropna(subset=list(required)).drop_duplicates(
                    subset=["gene_symbol"], keep="first"
                )
                return {
                    str(row.gene_symbol).upper(): {
                        "chrom": str(row.chrom),
                        "start": int(row.start),
                        "end": int(row.end),
                        "strand": str(row.strand),
                    }
                    for row in compact.itertuples(index=False)
                }
        gtf_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "databases",
            "gencode.v49.primary_assembly.annotation.gtf",
        )
    gene_dict = {}
    if not os.path.exists(gtf_path): return gene_dict
    with open(gtf_path, 'r') as f:
        for line in f:
            if line.startswith('#') or '\tgene\t' not in line: continue
            parts = line.strip().split('\t')
            if len(parts) < 9: continue
            if 'gene_name "' in parts[8]:
                sym = parts[8].split('gene_name "')[1].split('"')[0].upper()
                if sym not in gene_dict:
                    gene_dict[sym] = {'chrom': parts[0], 'start': int(parts[3]), 'end': int(parts[4]), 'strand': parts[6]}
    return gene_dict


@st.cache_data(show_spinner=False)
def compute_2d_projections(matrix: np.ndarray, method: str):
    if method == "PCA":
        return PCA(n_components=2, random_state=42).fit_transform(matrix)
    elif method == "UMAP":
        return umap.UMAP(n_components=2, metric="jaccard", random_state=42, min_dist=0.3).fit_transform(matrix)
    elif method == "t-SNE":
        return TSNE(n_components=2, metric="jaccard", random_state=42, init="pca", learning_rate="auto").fit_transform(matrix)
    return None


def cosine_similarity_numpy(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    dot_product = np.dot(A, B.T)
    norm_A = np.linalg.norm(A, axis=1, keepdims=True)
    norm_B = np.linalg.norm(B, axis=1, keepdims=True)
    norms = np.dot(norm_A, norm_B.T)
    norms[norms == 0] = 1e-10
    return dot_product / norms


def find_elbow_cutoff_py(x: np.ndarray, increasing: bool = True) -> float:
    x_finite = x[np.isfinite(x)]
    if len(x_finite) < 10: return float(np.quantile(x_finite, 0.20))
    x_sorted = np.sort(x_finite) if increasing else np.sort(x_finite)[::-1]
    n = len(x_sorted)
    xs = np.linspace(0, 1, n)
    ys = (x_sorted - x_sorted.min()) / (x_sorted.max() - x_sorted.min() + 1e-12)
    p1 = np.array([xs[0], ys[0]])
    p2 = np.array([xs[-1], ys[-1]])
    line_vec = p2 - p1
    line_len = np.linalg.norm(line_vec)
    distances = np.abs(np.cross(line_vec, p1 - np.column_stack([xs, ys]))) / line_len
    return float(x_sorted[np.argmax(distances)])


def parse_sample_metadata(name: str) -> tuple[str, str]:
    raw = str(name).strip()
    tokens = [t for t in re.split(r'[_.\-:]+', raw) if t]
    if not tokens: return raw, "Sample"
    cohort_group = tokens[0]
    display_label = f"{tokens[0]}_{tokens[-1]}" if len(tokens) > 1 and len(raw) > 18 else raw
    return display_label, cohort_group


def run_exploratory_section2(overlap_df: pd.DataFrame, method="K-Means", n_clusters=15, dtc_thresh=0.65, min_n_over=2, max_n_over=20, max_display_peaks=1000, random_seed=42):
    n_samples = overlap_df.shape[1]
    row_sums = overlap_df.sum(axis=1)
    df_filt = overlap_df[(row_sums >= min_n_over) & (row_sums <= max_n_over)].copy()
    if df_filt.empty: return None, "empty"

    matrix = df_filt.values
    sample_cols = list(df_filt.columns)
    active_samples_series = df_filt[sample_cols].apply(lambda row: ", ".join([col for col, val in row.items() if val == 1]), axis=1)

    coords = compute_2d_projections(matrix, method)
    cols = [f"{method}1", f"{method}2"] if method != "PCA" else ["PC1", "PC2"]
    scatter_df = pd.DataFrame(coords, columns=cols, index=df_filt.index)

    max_possible_k = min(n_clusters, max(2, (2 ** n_samples) - 1))
    kmeans_2d = KMeans(n_clusters=max_possible_k, random_state=random_seed, n_init=10)
    scatter_df['Cluster_2D'] = kmeans_2d.fit_predict(coords)
    scatter_df['Cluster'] = [f"Cluster {c + 1}" for c in scatter_df['Cluster_2D']]
    scatter_df['Active_Samples'] = active_samples_series.values
    scatter_df['Peak_ID'] = df_filt.index

    if len(scatter_df) > 4000:
        scatter_df = scatter_df.sample(n=4000, random_state=random_seed)

    fig = px.scatter(
        scatter_df, x=cols[0], y=cols[1], color="Cluster", hover_name="Peak_ID",
        hover_data={"Active_Samples": True, "Cluster": True, cols[0]: ":.3f", cols[1]: ":.3f"},
        title=f"{method} 2D Projection with 2D K-Means (k={max_possible_k}, {len(scatter_df):,} Displayed Peaks)",
        color_discrete_sequence=px.colors.qualitative.Plotly
    )
    fig.update_traces(marker=dict(size=6, opacity=0.75))
    fig.update_layout(height=680, template="plotly_dark")
    return fig, "plotly"


def run_prototype_mining(consensus_df: pd.DataFrame, min_cells=1, max_cells=20, sample_size=5000, distance_threshold=0.65, min_cluster_ratio=0.005, min_std=0.05, top_n_display=25, random_seed=42):
    if random_seed is not None: np.random.seed(random_seed)
    n_samples = consensus_df.shape[1]
    safe_min = max(1, min(min_cells, n_samples))
    safe_max = max(safe_min, min(max_cells, n_samples))

    row_sums = consensus_df.sum(axis=1)
    mat_filt = consensus_df[(row_sums >= safe_min) & (row_sums <= safe_max)]
    if mat_filt.empty: return None, None

    patterns = mat_filt.astype(str).values
    pattern_strings = ["".join(row) for row in patterns]
    pattern_df = pd.DataFrame({'peak_id': mat_filt.index, 'pattern': pattern_strings})
    summary = pattern_df.groupby('pattern').size().reset_index(name='n_peaks').sort_values('n_peaks', ascending=False)

    unique_patterns = summary['pattern'].values
    weights = summary['n_peaks'].values
    pattern_mat = np.array([[int(c) for c in pat] for pat in unique_patterns], dtype=np.float32)

    if len(unique_patterns) > sample_size:
        sample_idx = np.random.choice(len(unique_patterns), size=sample_size, replace=False, p=weights / weights.sum())
    else:
        sample_idx = np.arange(len(unique_patterns))

    sampled_mat = pattern_mat[sample_idx]
    sampled_weights = weights[sample_idx]

    dist_matrix = pdist(sampled_mat, metric='jaccard')
    Z = linkage(dist_matrix, method='average')
    raw_clusters = fcluster(Z, t=distance_threshold, criterion='distance')
    min_size = max(1, int(len(sampled_mat) * min_cluster_ratio))
    unique_cls, counts = np.unique(raw_clusters, return_counts=True)
    valid_clusters = unique_cls[counts >= min_size]
    pruned = np.array([cl if cl in valid_clusters else 0 for cl in raw_clusters])

    proto_dict = {}
    valid_active = [cl for cl in np.unique(pruned) if cl != 0] or list(unique_cls)
    for cl in valid_active:
        mask = (pruned == cl)
        proto_dict[cl] = np.average(sampled_mat[mask], axis=0, weights=sampled_weights[mask])

    proto_mat = np.array(list(proto_dict.values()))
    proto_clusters = list(proto_dict.keys())
    del dist_matrix; gc.collect()

    sim = cosine_similarity_numpy(pattern_mat, proto_mat)
    sorted_sim = np.sort(sim, axis=1)[:, ::-1]
    best_score = sorted_sim[:, 0]
    second_score = sorted_sim[:, 1] if sorted_sim.shape[1] > 1 else np.zeros_like(best_score)
    assigned_clusters = [proto_clusters[i] for i in np.argmax(sim, axis=1)]

    assignments = pd.DataFrame({'pattern': unique_patterns, 'assigned_cluster': assigned_clusters, 'best_score': best_score, 'second_score': second_score, 'margin': best_score - second_score, 'n_peaks': weights})
    final_table = pattern_df.merge(assignments, on="pattern", how="left")
    filtered_peaks = final_table[final_table['best_score'] > 0.1].copy()
    if filtered_peaks.empty: filtered_peaks = final_table.copy()

    raw_counts = filtered_peaks['assigned_cluster'].value_counts()
    cluster_remap = {raw_id: i + 1 for i, raw_id in enumerate(raw_counts.index)}
    filtered_peaks['clean_cluster_id'] = filtered_peaks['assigned_cluster'].map(cluster_remap)

    proto_df = pd.DataFrame(proto_mat, index=[cluster_remap.get(cid, cid) for cid in proto_clusters], columns=consensus_df.columns)
    proto_df_spec = proto_df[proto_df.std(axis=1) >= min_std].copy()
    if proto_df_spec.empty: proto_df_spec = proto_df.copy()

    proto_df_top = proto_df_spec.head(top_n_display)
    proto_df_top.index = [f"Prototype {int(i)}" for i in proto_df_top.index]

    col_dists = pdist(proto_df_top.values.T, metric='correlation')
    col_order = dendrogram(linkage(col_dists, method='average'), no_plot=True)['leaves']
    proto_df_top = proto_df_top.iloc[:, col_order]

    raw_cols = list(proto_df_top.columns)
    parsed = [parse_sample_metadata(c) for c in raw_cols]
    display_cols = [p[0] for p in parsed]
    groups = [p[1] for p in parsed]
    unique_groups = sorted(list(dict.fromkeys(groups)))

    cmap_g = plt.get_cmap('Set2' if len(unique_groups) <= 8 else 'tab10')
    g_hex = [matplotlib.colors.to_hex(cmap_g(i / max(1, len(unique_groups) - 1))) for i in range(len(unique_groups))]
    g_to_idx = {g: i for i, g in enumerate(unique_groups)}
    col_group_idx = np.array([[g_to_idx[g] for g in groups]])

    g_cmap = []
    for i in range(len(unique_groups)):
        g_cmap.extend([[i / len(unique_groups), g_hex[i]], [(i + 1) / len(unique_groups), g_hex[i]]])

    fig_proto = make_subplots(rows=2, cols=1, row_heights=[0.04, 0.96], shared_xaxes=True, vertical_spacing=0.015)
    fig_proto.add_trace(go.Heatmap(
        z=col_group_idx, x=display_cols, y=["Group"], colorscale=g_cmap, showscale=False,
        customdata=np.array([[raw_cols[j], groups[j]] for j in range(len(raw_cols))]).reshape(1, len(raw_cols), 2),
        hovertemplate="<b>Full Sample:</b> %{customdata[0]}<br><b>Group:</b> %{customdata[1]}<extra></extra>"
    ), row=1, col=1)

    grid_data = np.empty((len(proto_df_top), len(raw_cols)), dtype=object)
    for r in range(len(proto_df_top)):
        for c in range(len(raw_cols)):
            grid_data[r, c] = (raw_cols[c], groups[c])

    fig_proto.add_trace(go.Heatmap(
        z=proto_df_top.values, x=display_cols, y=list(proto_df_top.index), colorscale='YlGnBu', customdata=grid_data,
        colorbar=dict(title=dict(text="Mean Presence", side="top", font=dict(size=10)), lenmode="fraction", len=0.30, thickness=12, yanchor="top", y=1.0, x=-0.16, xanchor="right"),
        hovertemplate="<b>Full:</b> %{customdata[0]}<br><b>Group:</b> %{customdata[1]}<br><b>Prototype:</b> %{y}<br><b>Mean Presence:</b> %{z:.3f}<extra></extra>"
    ), row=2, col=1)

    for i, g_val in enumerate(unique_groups):
        fig_proto.add_trace(go.Scatter(x=[None], y=[None], mode='markers', marker=dict(size=10, symbol='square', color=g_hex[i]), name=g_val, legendgroup="Group", legendgrouptitle_text="Group", showlegend=True))

    fig_proto.update_layout(
        title=dict(text=f"Epigenetic Prototypes (Top {len(proto_df_top)} Signatures)", font=dict(size=14)),
        xaxis1=dict(showticklabels=False), xaxis2=dict(side='bottom', tickangle=-45, dtick=1, tickfont=dict(size=9.5)),
        yaxis1=dict(showticklabels=False), yaxis2=dict(showticklabels=True, autorange='reversed', tickfont=dict(size=10)),
        height=max(550, len(proto_df_top) * 22 + 200), margin=dict(l=140, t=50, b=120, r=20),
        template="plotly_white", legend=dict(y=0.65, x=-0.16, yanchor="top", xanchor="right")
    )
    return filtered_peaks, fig_proto
