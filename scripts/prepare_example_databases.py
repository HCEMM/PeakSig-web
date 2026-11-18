#!/usr/bin/env python3
"""Build and register the four redistributable PeakSig example collections."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


APP_ROOT = Path(__file__).resolve().parents[1]
COLLECTIONS = {
    "tcga_atac": {
        "label": "TCGA ATAC",
        "context": "Cancer",
        "assay": "Chromatin accessibility",
        "reference_type": "Tumors",
        "defaults": {
            "target_factor": "ATAC",
            "grouping_annotation": "cancer_type",
            "min_samples_per_factor_label": 1,
            "min_samples_per_row": 1,
        },
    },
    "sclc_cell_line": {
        "label": "SCLC (cell line H3K27ac)",
        "context": "Cancer",
        "assay": "Histone modification",
        "reference_type": "Cell lines",
        "defaults": {
            "target_factor": "H3K27ac",
            "grouping_annotation": "Subtype",
            "min_samples_per_factor_label": 1,
            "min_samples_per_row": 1,
        },
    },
    "nci_60_cell_line": {
        "label": "NCI-60 (cell line)",
        "context": "Cancer",
        "assay": "Histone modification",
        "reference_type": "Cell lines",
        "defaults": {
            "grouping_annotation": "OncoTree1",
            "min_samples_per_factor_label": 1,
            "min_samples_per_row": 1,
        },
    },
    "fetal_lung": {
        "label": "Fetal Lung scATAC",
        "context": "Normal / developmental",
        "assay": "Chromatin accessibility",
        "reference_type": "Developmental tissue",
        "defaults": {
            "target_factor": "ATAC",
            "grouping_annotation": "cell_type",
            "min_samples_per_factor_label": 1,
            "min_samples_per_row": 1,
        },
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def make_registry(collection_ids: list[str]) -> dict:
    entries = []
    for collection_id in collection_ids:
        spec = COLLECTIONS[collection_id]
        entries.append(
            {
                "id": collection_id,
                "label": spec["label"],
                "genome": "hg38",
                "bedxp2": f"bedxp/{collection_id}.500bp.bedxp2",
                "tracks": f"database_track_exports/{collection_id}.tracks.csv",
                "metadata": f"database_track_exports/{collection_id}.metadata.csv",
                "annotation": f"database_track_exports/{collection_id}.annotation.csv",
                "context": spec["context"],
                "assay": spec["assay"],
                "reference_type": spec["reference_type"],
                "defaults": spec["defaults"],
            }
        )
    return {
        "schema_version": 1,
        "default_genome": "hg38",
        "genomes": {
            "hg38": {
                "fasta": "auxillary/OPTIONAL_hg38.fa",
                "fasta_index": "auxillary/OPTIONAL_hg38.fa.fai",
                "chrom_sizes": "auxillary/hg38.fa.sizes",
                "gap_annotation": "auxillary/OPTIONAL_hg38.gaps.bed",
                "gene_index": "auxillary/gencode.v49.genes.tsv",
                "rsid_lookup": "auxillary/OPTIONAL_rsid_coordinates.parquet",
            }
        },
        "application_resources": {
            "motif_jaspar": "../../assets/motifs/JASPAR2024_CORE_vertebrates_non-redundant.jaspar",
            "motif_meme": "../../assets/motifs/JASPAR2024_CORE_vertebrates_non-redundant.meme",
            "tcga_expression": "auxillary/OPTIONAL_TCGA_expression.parquet",
            "tcga_survival": "auxillary/OPTIONAL_TCGA_survival.tsv",
        },
        "databases": entries,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--example-root",
        type=Path,
        default=APP_ROOT.parent / "example_database",
        help="Folder containing the exported example BED collections.",
    )
    parser.add_argument(
        "--tool-root",
        type=Path,
        default=APP_ROOT.parent / "peaksig_tool",
        help="PeakSig command-line repository containing scripts/build_bedxp2.py.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=APP_ROOT / "example_runtime" / "databases",
        help="Generated website database directory.",
    )
    parser.add_argument(
        "--collections",
        nargs="+",
        choices=tuple(COLLECTIONS),
        default=list(COLLECTIONS),
    )
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--force", action="store_true", help="Rebuild existing indexes.")
    parser.add_argument(
        "--registry-only",
        action="store_true",
        help="Write the portable registry without constructing indexes.",
    )
    args = parser.parse_args()

    example_root = args.example_root.expanduser().resolve()
    tool_root = args.tool_root.expanduser().resolve()
    output = args.output.expanduser().resolve()
    builder = tool_root / "scripts" / "build_bedxp2.py"
    chrom_sizes = tool_root / "examples" / "hg38.fa.sizes"
    if not builder.is_file():
        parser.error(f"PeakSig BEDXP2 builder not found: {builder}")
    if not chrom_sizes.is_file():
        parser.error(f"hg38 chromosome sizes not found: {chrom_sizes}")

    bedxp_dir = output / "bedxp"
    export_dir = output / "database_track_exports"
    aux_dir = output / "auxillary"
    for directory in (bedxp_dir, export_dir, aux_dir):
        directory.mkdir(parents=True, exist_ok=True)

    shutil.copy2(chrom_sizes, aux_dir / "hg38.fa.sizes")
    gene_index = APP_ROOT / "example_resources" / "gencode.v49.genes.tsv"
    if gene_index.is_file():
        shutil.copy2(gene_index, aux_dir / gene_index.name)

    manifest_entries = []
    for collection_id in args.collections:
        source = example_root / collection_id
        if not source.is_dir():
            parser.error(f"Example collection not found: {source}")
        for kind in ("tracks", "metadata", "annotation"):
            source_table = source / f"{kind}.csv"
            if not source_table.is_file():
                parser.error(f"Required example table not found: {source_table}")
            shutil.copy2(source_table, export_dir / f"{collection_id}.{kind}.csv")

        index_path = bedxp_dir / f"{collection_id}.500bp.bedxp2"
        if not args.registry_only and (args.force or not index_path.is_file()):
            command = [
                sys.executable,
                str(builder),
                "--bed-list",
                "bed_files.txt",
                "--chromsizes",
                str(chrom_sizes),
                "--bin-size",
                "500",
                "--threads",
                str(max(1, args.threads)),
                "--out",
                str(index_path),
            ]
            print(f"[PeakSig] Building {collection_id}...")
            subprocess.run(command, cwd=source, check=True)

        manifest_entries.append(
            {
                "id": collection_id,
                "source": str(source),
                "bedxp2": str(index_path),
                "bedxp2_sha256": sha256(index_path) if index_path.is_file() else None,
            }
        )

    registry_path = output / "database_registry.json"
    registry_path.write_text(
        json.dumps(make_registry(args.collections), indent=2) + "\n", encoding="utf-8"
    )
    (output / "build_manifest.json").write_text(
        json.dumps(
            {
                "created_at": datetime.now(timezone.utc).isoformat(),
                "genome": "hg38",
                "bin_size": 500,
                "collections": manifest_entries,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[PeakSig] Wrote {registry_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
