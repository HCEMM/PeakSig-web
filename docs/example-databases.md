# Running with the example databases

## Source data

Download the following from [Databases for PeakSig on Zenodo](https://doi.org/10.5281/zenodo.24687467). Put them in a single directory, unextracted:

- `tcga_atac.zip` — the updated replicate-consensus TCGA ATAC tracks;
- `sclc_cell_line.zip`;
- `nci_60_cell_line.zip`;
- `fetal_lung.zip`.

Each archive contains BED3 tracks, the ordered `bed_files.txt` list, and `tracks.csv`, `metadata.csv`, and `annotation.csv`. The external example manifest is useful for data provenance but is not read by setup. Prebuilt indexes are not needed. An unpacked collection folder with the same contents is also supported; if both forms are present, setup uses the ZIP.

## Build and registration

From `peaksig_website`:

```bash
./setup_example_site.sh --example-root /absolute/path/to/zenodo-downloads
```

The script uses `../peaksig_tool/scripts/build_bedxp2.py` and creates:

```text
example_runtime/databases/
├── bedxp/*.bedxp2
├── database_track_exports/*.csv
├── auxillary/
├── build_manifest.json
└── database_registry.json
```

Setup checks that the track IDs and names agree across the BED list, metadata, and annotation. All four indexes use `peaksig_tool/examples/hg38.main.chromsizes` (24 chromosomes, `chr1`–`chr22`, `chrX`, `chrY`), identical to the sizes file in the TCGA archive. Indexes are reused only if the build inputs and stored index checksums still match. Add `--force` to rebuild them.

When rebuilt from the released ZIPs with those sizes, TCGA ATAC and fetal lung match the prebuilt Zenodo files byte for byte. SCLC and NCI-60 retain the same indexed data; their BEDXP2 files differ only in the stored original input-interval counters.

## Supported demonstrations

### TCGA ATAC

Use for pan-cancer accessibility enrichment, grouping tracks by `cancer_type`, or constructing locus-by-tumor overlap matrices.

### SCLC H3K27ac

Use for cell-line enhancer comparisons. The default factor is H3K27ac and the default grouping annotation is `Subtype`.

### NCI-60

Select a histone modification and compare cell lines through the `OncoTree1`, `OncoTree2`, or `OncoTree3` annotations.

### Fetal lung scATAC

Use for developmental lung cell-type enrichment and overlap profiles. The default factor is ATAC and the default grouping is `cell_type`.

## Recommended first test

1. Open **Reference Enrichment**.
2. Upload `example_files/1_reference_enrichment/ASCL1_H2K27ac_SCLC_s.bed`.
3. Select **SCLC (cell line H3K27ac)**.
4. Run the analysis and refine results by `Subtype`.
5. Download the consolidated table. For Plotly figure export, see the [Chrome setup instructions](installation.md#figure-export).

## Optional resources

The registry contains explicit `OPTIONAL_*` placeholders for large assets. Replace them with real paths—or point `PEAKSIG_DB_REGISTRY` to a full registry—to enable motif sequence scanning, pasted rsID resolution, and TCGA expression/survival pages.
