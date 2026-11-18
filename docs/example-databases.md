# Running with the example databases

## Source data

`example_database` contains gzip-compressed BED3 tracks plus `tracks.csv`, `metadata.csv`, and `annotation.csv` for each collection. These are source files, not prebuilt PeakSig indexes.

## Build and registration

From `peaksig_website`:

```bash
.venv/bin/python scripts/prepare_example_databases.py --threads 8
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

Existing indexes are reused. Add `--force` to rebuild them.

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
5. Download the consolidated table and figure.

## Optional resources

The registry contains explicit `OPTIONAL_*` placeholders for large assets. Replace them with real paths—or point `PEAKSIG_DB_REGISTRY` to a full registry—to enable motif sequence scanning, pasted rsID resolution, and TCGA expression/survival pages.
