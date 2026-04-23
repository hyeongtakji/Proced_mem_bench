"""Run OSWorld leave-one-out retrieval evaluation with user annotations."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from procedural_memory_benchmark.osworld import OSWorldBenchmarkRunner


def parse_k_values(raw: str):
    values = []
    for part in raw.split(","):
        part = part.strip()
        if part:
            values.append(int(part))
    if not values:
        raise ValueError("--k-values must contain at least one integer")
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-path",
        default=None,
        help="External OSWorld checkout. Defaults to OSWORLD_REPO_PATH.",
    )
    parser.add_argument(
        "--trajectory-root",
        default=None,
        help="Optional OSWorld result root. Defaults to OSWORLD_TRAJECTORY_ROOT.",
    )
    parser.add_argument(
        "--annotations-path",
        default=None,
        help="JSON or CSV annotations. Defaults to OSWORLD_ANNOTATIONS_PATH.",
    )
    parser.add_argument(
        "--levels",
        nargs="+",
        default=["l1", "l2", "both"],
        help="Evaluation levels: l1, l2, both.",
    )
    parser.add_argument(
        "--k-values",
        default="1,3,5,10",
        help="Comma-separated k values for P/R/F1/NDCG.",
    )
    parser.add_argument("--output-dir", default=None, help="Directory for result JSON.")
    parser.add_argument(
        "--max-examples",
        type=int,
        default=None,
        help="Optional quick-run limit over loaded examples.",
    )
    args = parser.parse_args()

    runner = OSWorldBenchmarkRunner.from_paths(
        repo_path=args.repo_path,
        trajectory_root=args.trajectory_root,
        annotations_path=args.annotations_path,
        k_values=parse_k_values(args.k_values),
        output_dir=args.output_dir,
    )

    example_ids = None
    if args.max_examples is not None:
        example_ids = [example.example_id for example in runner.examples[: args.max_examples]]

    result = runner.run(levels=args.levels, example_ids=example_ids, save_results=True)
    print(json.dumps(result.metrics_by_level, indent=2))
    print(f"Saved results: {result.output_path}")


if __name__ == "__main__":
    main()
