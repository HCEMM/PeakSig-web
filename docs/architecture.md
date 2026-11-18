# Architecture

## Components

| Component | Responsibility |
|---|---|
| `app_v1.py` | Streamlit entry point and workflow routing |
| `views/` | Workflow controls, rendering, and page-specific orchestration |
| `peaksig/` | Validation, engine adapter, clustering, motifs, heatmaps, and shared UI services |
| `config.py` | Database registry and auxiliary-resource resolution |
| `peaksig_tool` | Rust enrichment engine, sparse matrix engine, and BEDXP2 builder |
| `example_database` | Rebuildable BED tracks with track metadata and annotations |

## Execution flow

1. The website validates an uploaded BED or matrix.
2. `PeakSigEngine` invokes the configured Rust executable.
3. Rust memory-maps the selected BEDXP2 database and returns enrichment or sparse overlap output.
4. Python merges output with metadata and annotations.
5. Streamlit renders interactive tables, enrichment plots, heatmaps, and downloads.

Large matrices should remain sparse until a bounded visualization explicitly requires dense values.
