"""Download and inspect a small sample of public OSWorld trajectory archives."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from procedural_memory_benchmark.osworld.public_trajs import (
    DEFAULT_PUBLIC_DATASET_REPO,
    download_dataset_archives,
    inspect_archive,
    safe_extract_zip,
    select_archive_paths,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inventory-json",
        required=True,
        help="Path to public_dataset_inventory.json from list_public_trajs.py.",
    )
    parser.add_argument(
        "--repo-id",
        default=DEFAULT_PUBLIC_DATASET_REPO,
        help="Dataset repo ID. Defaults to the public verified OSWorld trajectories dataset.",
    )
    parser.add_argument(
        "--revision",
        default="main",
        help="Dataset revision to sample from.",
    )
    parser.add_argument(
        "--pattern",
        default=None,
        help="Optional fnmatch pattern for archive paths, for example '*gpt-4o*.zip'.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=3,
        help="Maximum number of archives to sample.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory where archives, extracts, and manifests are stored.",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Redownload archives even if they already exist locally.",
    )
    args = parser.parse_args()

    inventory_path = Path(args.inventory_json).expanduser().resolve()
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    archive_paths = select_archive_paths(
        inventory.get("entries", []),
        pattern=args.pattern,
        limit=args.limit,
    )
    if not archive_paths:
        raise SystemExit("No matching zip archives found in inventory.")

    output_dir = Path(args.output_dir).expanduser().resolve()
    download_dir = output_dir / "downloads"
    extract_dir = output_dir / "extracted"
    manifest_dir = output_dir / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)

    local_archives = download_dataset_archives(
        args.repo_id,
        archive_paths,
        output_dir=download_dir,
        revision=args.revision,
        force_download=args.force_download,
    )

    summary = {"sampled_archives": [], "count": 0}
    for archive_path in local_archives:
        extracted_root = safe_extract_zip(archive_path, extract_dir)
        manifest = inspect_archive(archive_path, extracted_root=extracted_root)
        manifest_path = manifest_dir / (archive_path.stem + ".json")
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        summary["sampled_archives"].append(
            {
                "archive_path": str(archive_path),
                "manifest_path": str(manifest_path),
                "extracted_root": str(extracted_root),
                "candidate_result_dir_count": manifest["candidate_result_dir_count"],
                "example_id_candidates": manifest["example_id_candidates"][:10],
            }
        )

    summary["count"] = len(summary["sampled_archives"])
    summary_path = output_dir / "sample_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote sample summary: {summary_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
