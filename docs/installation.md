# Installation

## Requirements

- macOS or Linux, with Git and `curl` or `wget` for terminal downloads;
- either Python 3.12 or [Conda](https://docs.conda.io/projects/conda/en/latest/user-guide/install/index.html), which can install Python 3.12 during setup;
- Rust 1.85 or newer;
- around 5–10 GB of free space for the environments, downloads, and index builds.

## Fresh install from Zenodo

The [README Quick Start](../README.md#quick-start) provides one pasteable command block for a fresh install. To go step by step:

1. Clone the tool and website into a new directory so their checkouts are siblings:

   ```bash
   mkdir -p peaksig-demo/example_database
   cd peaksig-demo
   git clone https://github.com/HCEMM/PeakSig.git peaksig_tool
   git clone https://github.com/HCEMM/PeakSig-web.git peaksig_website
   ```

2. Before running setup, save the four ZIPs from [Databases for PeakSig on Zenodo](https://doi.org/10.5281/zenodo.24687467) into `peaksig-demo/example_database/`. Use your browser, or paste this from `peaksig-demo/` after cloning:

   ```bash
   for archive in tcga_atac.zip sclc_cell_line.zip nci_60_cell_line.zip fetal_lung.zip; do
     curl -fL --retry 3 "https://zenodo.org/api/records/24687467/files/${archive}/content" \
       -o "example_database/${archive}" || break
   done
   ```

   If a download fails, rerun it before starting setup. Leave the ZIPs compressed. You do not need the prebuilt BEDXP2 files. The default setup needs all four ZIPs.

3. Build the tool, create the Python environment, and install the four references:

   ```bash
   cd peaksig_website
   ./setup_example_site.sh
   ```

   Setup creates `.venv` in the website checkout. It uses Python 3.12 if already installed, otherwise it uses Conda to install Python 3.12 from conda-forge in that folder. You can run this from Conda `base`; setup does not install into or modify `base`, and you do not need to activate the project environment. The website dependencies in `requirements-app.txt` target Python 3.12, so use that version even if your system Python is newer.

   Setup builds every example index with the same bundled 24-chromosome hg38 sizes file (`chr1`–`chr22`, `chrX`, `chrY`). Wait for `Example installation: OK`.

4. Start PeakSig and open [http://127.0.0.1:8501](http://127.0.0.1:8501):

   ```bash
   ./run_example_site.sh --server.address 127.0.0.1
   ```

   Try the [SCLC Reference Enrichment example](example-databases.md#recommended-first-test) to check that the app can query the rebuilt indexes.

## TCGA ATAC only with wget

If you only want to test TCGA ATAC, run this from `peaksig_website/` after cloning both repositories. The `--collections tcga_atac` argument tells setup not to look for the other three ZIPs:

```bash
mkdir -p ../example_database
wget -O ../example_database/tcga_atac.zip \
  https://zenodo.org/api/records/24687467/files/tcga_atac.zip/content &&
  ./setup_example_site.sh --collections tcga_atac
```

If you downloaded the ZIP through your browser, save it in the same folder and run just the setup command. Then start the app with `./run_example_site.sh --server.address 127.0.0.1` and select **TCGA ATAC** as the reference database.

## Setup options and updates

If you saved the ZIPs elsewhere, set `PEAKSIG_EXAMPLE_DATABASE` to that directory. To choose a particular Python 3.12 executable when creating `.venv`, set `PEAKSIG_PYTHON` to its absolute path. You can also build a subset:

```bash
PEAKSIG_EXAMPLE_DATABASE=/absolute/path/to/zenodo-downloads \
  ./setup_example_site.sh --collections sclc_cell_line fetal_lung
```

To update an existing demo, update both checkouts and rerun `./setup_example_site.sh`. It reuses a working Python 3.12 environment and matching indexes. If `.venv` was created with a different Python version or has conflicting packages, move that folder aside before rerunning setup. The script does not overwrite an environment made with a different version.

If you supply your own `peaksig_matrix` binary, verify that its `--help` lists `--include-track-stats`, which Epigenetic Context needs. The setup script builds a compatible version automatically.

Epigenetic Context accepts up to 200,000 input intervals per run. Use **Large
inputs → Subsample larger inputs** to select a reproducible subset from a
larger query.

## Figure export

Interactive figures work without a server browser. SVG and PNG preparation through Kaleido requires Chrome or Chromium:

```bash
.venv/bin/plotly_get_chrome -y
```

Run this command as the same account that launches Streamlit, then restart PeakSig. Alternatively set `PEAKSIG_CHROME_PATH` to an existing executable.
