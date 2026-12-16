<p align="center">
  <img src="assets/peaksig-logo-full.svg" alt="PeakSig" width="360">
</p>

# PeakSig Website

> **Under development.** Features, defaults, and documentation may change.

PeakSig Website connects a workflow-oriented Streamlit interface to the standalone PeakSig Rust engine and BEDXP2 reference collections.

## Start the demonstration

```bash
cd peaksig_website
./setup_example_site.sh
./run_example_site.sh
```

The demonstration uses four redistributable hg38 collections: TCGA ATAC, SCLC H3K27ac cell lines, NCI-60 histone profiles, and fetal-lung scATAC profiles.

## Documentation

- [Installation](installation.md)
- [Example database preparation](example-databases.md)
- [Production deployment](deployment.md)
- [Architecture](architecture.md)
- [Troubleshooting](troubleshooting.md)

The Rust engine and database builder are documented separately in the sibling `peaksig_tool` repository.
