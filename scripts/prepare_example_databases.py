#!/usr/bin/env python3
"""Build and register the four redistributable PeakSig example collections."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from zipfile import BadZipFile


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


def build_signature(source: Path, builder: Path, chrom_sizes: Path, beds: list[Path]) -> str:
    digest = hashlib.sha256()
    pairing = source / "bed_manifest.csv"
    manifest = [pairing] if pairing.is_file() else []
    for path in (builder, chrom_sizes, source / "bed_files.txt", *manifest, *beds):
        digest.update(bytes.fromhex(sha256(path)))
    return digest.hexdigest()


def make_registry(collection_ids: list[str], output: Path) -> dict:
    motif_dir = os.path.relpath(APP_ROOT / "assets" / "motifs", output)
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
            "motif_jaspar": f"{motif_dir}/JASPAR2024_CORE_vertebrates_non-redundant.jaspar",
            "motif_meme": f"{motif_dir}/JASPAR2024_CORE_vertebrates_non-redundant.meme",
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
        default=Path(os.environ.get("PEAKSIG_EXAMPLE_DATABASE", APP_ROOT.parent / "example_database")),
        help="Folder containing the Zenodo ZIPs or extracted example BED collections.",
    )
    parser.add_argument(
        "--tool-root",
        type=Path,
        default=Path(os.environ.get("PEAKSIG_TOOL_DIR", APP_ROOT.parent / "peaksig_tool")),
        help="PeakSig command-line repository containing scripts/build_bedxp2.py.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(os.environ.get("PEAKSIG_DB_DIR", APP_ROOT / "example_runtime" / "databases")),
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
    if not builder.is_file():
        parser.error(f"PeakSig BEDXP2 builder not found: {builder}")
    if not builder.with_name("example_inputs.py").is_file() or not (
        tool_root / "examples" / "hg38.main.chromsizes"
    ).is_file():
        parser.error("Update the PeakSig tool checkout: Zenodo example helpers or hg38.main.chromsizes are missing.")
    sys.path.insert(0, str(builder.parent))
    from example_inputs import collection_dir, example_chromsizes, input_files
    chrom_sizes = example_chromsizes()

    bedxp_dir = output / "bedxp"
    export_dir = output / "database_track_exports"
    aux_dir = output / "auxillary"
    for directory in (bedxp_dir, export_dir, aux_dir):
        directory.mkdir(parents=True, exist_ok=True)

    shutil.copy2(chrom_sizes, aux_dir / "hg38.fa.sizes")
    gene_index = APP_ROOT / "example_resources" / "gencode.v49.genes.tsv"
    if gene_index.is_file():
        shutil.copy2(gene_index, aux_dir / gene_index.name)

    manifest_path = output / "build_manifest.json"
    previous = {}
    if manifest_path.is_file():
        try:
            previous = {
                entry["id"]: entry
                for entry in json.loads(manifest_path.read_text(encoding="utf-8"))["collections"]
            }
        except (ValueError, KeyError, TypeError):
            pass  # An invalid or old manifest cannot establish freshness.
    manifest_entries = []
    for collection_id in args.collections:
        try:
            source = collection_dir(example_root, collection_id, output / ".datasets")
            beds = input_files(source)
            example_chromsizes(source)
        except (OSError, ValueError, BadZipFile) as exc:
            parser.error(str(exc))
        index_path = bedxp_dir / f"{collection_id}.500bp.bedxp2"
        signature = build_signature(source, builder, chrom_sizes, beds)
        saved = previous.get(collection_id, {})
        index_sha = sha256(index_path) if index_path.is_file() else None
        is_current = (
            index_sha is not None
            and index_sha == saved.get("bedxp2_sha256")
            and signature == saved.get("input_sha256")
        )
        if not args.registry_only:
            if args.force or not is_current:
                # Write to the same filesystem and publish only a completed index.
                with tempfile.TemporaryDirectory(prefix=f".{collection_id}.", dir=bedxp_dir) as temp:
                    pending = Path(temp) / index_path.name
                    command = [
                        sys.executable, str(builder),
                        "--bed-list", "bed_files.txt",
                        "--chromsizes", str(chrom_sizes),
                        "--bin-size", "500",
                        "--threads", str(max(1, args.threads)),
                        "--out", str(pending),
                    ]
                    if (source / "bed_manifest.csv").is_file():
                        command.extend(["--bed-manifest", "bed_manifest.csv"])
                    print(f"[PeakSig] Building {collection_id}...", flush=True)
                    subprocess.run(command, cwd=source, check=True)
                    pending.replace(index_path)
                index_sha = sha256(index_path)
                is_current = True
            else:
                print(f"[PeakSig] Reusing {collection_id} (inputs and index verified).", flush=True)
        for kind in ("tracks", "metadata", "annotation"):
            shutil.copy2(source / f"{kind}.csv", export_dir / f"{collection_id}.{kind}.csv")

        manifest_entries.append(
            {
                "id": collection_id,
                "source": str(source),
                "bedxp2": str(index_path),
                "bedxp2_sha256": index_sha,
                "input_sha256": signature if is_current else None,
                "chrom_sizes_sha256": sha256(chrom_sizes),
                "track_count": len(beds),
            }
        )

    registry_path = output / "database_registry.json"
    registry_path.write_text(
        json.dumps(make_registry(args.collections, output), indent=2) + "\n", encoding="utf-8"
    )
    manifest_path.write_text(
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
