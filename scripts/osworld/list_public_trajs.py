"""List files in the public OSWorld trajectory dataset repository."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from procedural_memory_benchmark.osworld.public_trajs import (
    DEFAULT_PUBLIC_DATASET_REPO,
    build_inventory_report,
    list_public_dataset_entries,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-id",
        default=DEFAULT_PUBLIC_DATASET_REPO,
        help="Public Hugging Face dataset repo to inspect.",
    )
    parser.add_argument(
        "--revision",
        default="main",
        help="Dataset revision to inspect.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory for the generated inventory JSON.",
    )
    args = parser.parse_args()

    entries = list_public_dataset_entries(args.repo_id, revision=args.revision)
    report = build_inventory_report(entries, repo_id=args.repo_id, revision=args.revision)

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "public_dataset_inventory.json"
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote inventory: {output_path}")
    print(
        json.dumps(
            {
                "repo_id": report["repo_id"],
                "total_entries": report["total_entries"],
                "total_zip_files": report["total_zip_files"],
                "zip_total_bytes": report["zip_total_bytes"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
