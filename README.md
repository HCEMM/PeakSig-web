<p align="center">
  <img src="assets/branding/peaksig-logo-full.svg" alt="PeakSig" width="360">
</p>

# PeakSig Website

PeakSig Website is the Streamlit interface for the PeakSig genomic-region enrichment and annotation engine. It provides reference enrichment, gene-centric analysis, locus exploration, multi-sample pattern analysis, pseudobulk profiling, and epigenetic-context workflows.

This repository contains the web application only. The Rust overlap engine and BEDXP2 builder are maintained in the sibling [`peaksig_tool`](../peaksig_tool) repository. Redistributable demonstration tracks are maintained in [`example_database`](../example_database).

> PeakSig is a downstream analysis framework. It does not replace read alignment, quality control, normalization, peak calling, replicate-aware analysis, or differential-accessibility testing.

## Demonstration layout

Place the three folders beside one another:

```text
PeakSig_demo/
├── peaksig_tool/
├── peaksig_website/
└── example_database/
```

The example setup script builds BEDXP2 indexes from the exported BED tracks, copies their metadata and annotations into a generated runtime directory, and writes a portable database registry.

## Quick start

Requirements: Python 3.12, Rust 1.85 or newer, and approximately 5–10 GB of temporary/free space for environments and generated example indexes.

```bash
cd peaksig_website
chmod +x setup_example_site.sh run_example_site.sh
./setup_example_site.sh
./run_example_site.sh
```

Open the Streamlit address shown in the terminal, normally <http://localhost:8501>.

The initial setup:

1. creates a local Python virtual environment;
2. installs the pinned website dependencies;
3. compiles the sibling PeakSig Rust tool;
4. builds four hg38 example reference indexes;
5. generates `example_runtime/databases/database_registry.json`;
6. validates every executable, index, metadata table, and annotation table.

## Included example reference collections

| Displayed collection | Assay | Default grouping |
|---|---|---|
| TCGA ATAC | Chromatin accessibility | `cancer_type` |
| SCLC (cell line H3K27ac) | Histone modification | `Subtype` |
| NCI-60 (cell line) | Histone modification | `OncoTree1` |
| Fetal Lung scATAC | Chromatin accessibility | `cell_type` |

All bundled example tracks and queries use human hg38 coordinates.

## Example-mode scope

The four collections support the main interval-enrichment and matrix workflows. The compact GENCODE gene index is included for gene-coordinate generation. The following optional production assets are intentionally not included because of their size or redistribution requirements:

- hg38 FASTA and motif-sequence scanning resources;
- the full dbSNP rsID lookup;
- TCGA expression and clinical matrices;
- full ENCODE, Cistrome, and CATlas reference collections.

Pages that require those resources remain visible but show a missing-resource warning. See [Example databases](docs/example-databases.md) for supported demonstrations and how to attach additional resources.

Some built-in one-click examples were designed for the full ENCODE or Cistrome collections. In the compact demonstration, select one of the four installed example collections or attach the production registry before running those examples.

## Manual setup

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-app.txt

cd ../peaksig_tool
cargo build --release --locked
cd ../peaksig_website

.venv/bin/python scripts/prepare_example_databases.py --threads 8
./run_example_site.sh
```

Build only selected collections:

```bash
.venv/bin/python scripts/prepare_example_databases.py \
  --collections sclc_cell_line fetal_lung \
  --threads 8
```

## Configuration

The launch script sets portable defaults. Every path can also be overridden:

```bash
export PEAKSIG_TOOL_DIR=/path/to/peaksig_tool
export PEAKSIG_BINARY=/path/to/peaksig
export PEAKSIG_MATRIX_BINARY=/path/to/peaksig_matrix
export PEAKSIG_DB_DIR=/path/to/databases
export PEAKSIG_DB_REGISTRY=/path/to/database_registry.json
export PEAKSIG_MAX_THREADS=8
export PEAKSIG_CHROME_PATH=/path/to/chrome-or-chromium
```

## Documentation

- [Installation](docs/installation.md)
- [Running with the example databases](docs/example-databases.md)
- [Production deployment](docs/deployment.md)
- [Application architecture](docs/architecture.md)
- [Troubleshooting](docs/troubleshooting.md)
- [Contributing](CONTRIBUTING.md)

## Version, citation, and license

The current demonstration draft is **v0.1.0**. Citation and software-license information should be added when the PeakSig manuscript and public repositories are released. Until a license is added, the source remains under the default copyright terms of its authors.
