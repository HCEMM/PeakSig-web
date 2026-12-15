<p align="center">
  <img src="assets/branding/peaksig-logo-full.svg" alt="PeakSig" width="360">
</p>

# PeakSig Website

PeakSig Website is the Streamlit interface for the PeakSig genomic-region enrichment and annotation engine. It provides reference enrichment, gene-centric analysis, locus exploration, multi-sample pattern analysis, pseudobulk profiling, and epigenetic-context workflows.

This repository contains the web application. The Rust overlap engine and BEDXP2 builder are maintained in the [PeakSig command-line repository](https://github.com/HCEMM/PeakSig). The demo references are distributed separately as four BED and metadata archives.

> PeakSig is a downstream analysis framework. It does not replace read alignment, quality control, normalization, peak calling, replicate-aware analysis, or differential-accessibility testing.

## Demonstration layout

Clone the repositories beside one another. Download the [four dataset ZIPs on Zenodo](https://doi.org/10.5281/zenodo.24687467) into `example_database/` (or set `PEAKSIG_EXAMPLE_DATABASE` to your download folder):

```text
PeakSig_demo/
├── peaksig_tool/
├── peaksig_website/
└── example_database/
```

The example setup script builds BEDXP2 indexes from the exported BED tracks, copies their metadata and annotations into a generated runtime directory, and writes a portable database registry.
You do not need to download or unpack a prebuilt BEDXP2 file. See [the archive list](docs/example-databases.md#source-data).

## Quick start

Requirements: Python 3.12 or Conda, Rust 1.85 or newer, and approximately 5–10 GB of free space for environments and generated example indexes.

```bash
git clone https://github.com/HCEMM/PeakSig.git peaksig_tool
git clone https://github.com/HCEMM/PeakSig-web.git peaksig_website
cd peaksig_website
./setup_example_site.sh
./run_example_site.sh --server.address 127.0.0.1
```

Open the Streamlit address shown in the terminal, normally <http://localhost:8501>.

The initial setup:

1. creates a project-local Python 3.12 environment in `.venv`, using Conda if Python 3.12 is not already available;
2. installs the pinned website dependencies;
3. compiles the sibling PeakSig Rust tool;
4. builds all four hg38 reference indexes using the same 24-chromosome sizes file;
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

Some built-in one-click examples require the full ENCODE or Cistrome collections. For a first run with the four demo archives, use the [manual SCLC test](docs/example-databases.md#recommended-first-test).

## Manual setup

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-app.txt
.venv/bin/python -m pip check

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
export PEAKSIG_EXAMPLE_DATABASE=/path/to/zenodo-downloads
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

The current demonstration version is **v0.1.0**. The website is licensed under the [GNU General Public License, version 3](LICENSE.txt). For the example datasets, cite [Databases for PeakSig on Zenodo](https://doi.org/10.5281/zenodo.24687467).
