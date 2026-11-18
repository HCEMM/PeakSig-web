# Troubleshooting

## `PeakSig tool repository not found`

Keep `peaksig_tool` beside `peaksig_website`, or set `PEAKSIG_TOOL_DIR` to its absolute path.

## Missing BEDXP2 indexes

Run:

```bash
.venv/bin/python scripts/prepare_example_databases.py --threads 8
```

Use `--force` if a previous build was interrupted.

## Query produces no tracks

Confirm that query and reference coordinates use hg38 and matching chromosome names such as `chr1`. PeakSig uses 0-based, half-open BED coordinates.

## Optional resource is missing

The GitHub demonstration intentionally omits the multi-gigabyte hg38 FASTA, dbSNP lookup, and TCGA expression matrix. Install those resources and update the registry to enable the associated optional pages.

## SVG/PNG preparation fails

Install Chrome for Kaleido as the Streamlit user:

```bash
.venv/bin/plotly_get_chrome -y
```

Restart Streamlit. If the installed executable is nonstandard, export `PEAKSIG_CHROME_PATH`.

## Port 8501 is already in use

```bash
.venv/bin/python -m streamlit run app_v1.py --server.port 8502
```
