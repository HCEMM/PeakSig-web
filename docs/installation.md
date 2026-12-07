# Installation

## Requirements

- macOS or Linux;
- Python 3.12;
- Rust 1.85 or newer;
- the sibling `peaksig_tool` and `example_database` folders;
- sufficient free space for the Python environment, Rust build, temporary index files, and generated BEDXP2 databases.

## Automated setup

```bash
cd peaksig_website
./setup_example_site.sh
```

Use another Python executable or change index-building parallelism with:

```bash
PEAKSIG_PYTHON=/path/to/python3.12 \
PEAKSIG_BUILD_THREADS=4 \
./setup_example_site.sh
```

## Launch

```bash
./run_example_site.sh
```

The launcher validates the Rust executables, registry, indexes, metadata, and annotations before starting Streamlit.

Epigenetic Context requires a `peaksig_matrix` build that supports
`--include-track-stats`. If you are updating an existing installation, rebuild
the matrix executable from the updated PeakSig tool repository:

```bash
cd ../peaksig_tool
cargo build --release --locked --bin peaksig_matrix
./target/release/peaksig_matrix --help
```

Epigenetic Context accepts up to 200,000 input intervals per run. Use **Large
inputs → Subsample larger inputs** to select a reproducible subset from a
larger query.

## Figure export

Interactive figures work without a server browser. SVG and PNG preparation through Kaleido requires Chrome or Chromium:

```bash
.venv/bin/plotly_get_chrome -y
```

Run this command as the same account that launches Streamlit, then restart PeakSig. Alternatively set `PEAKSIG_CHROME_PATH` to an existing executable.
