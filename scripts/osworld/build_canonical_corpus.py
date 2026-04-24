"""Build a PMB canonical corpus from sampled or downloaded OSWorld results."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from procedural_memory_benchmark.osworld.public_trajs import (
    DEFAULT_PUBLIC_DATASET_REPO,
    build_canonical_corpus,
    load_metadata_lookup,
    summarize_canonical_records,
    write_jsonl,
)


def _parse_input_roots(raw_roots):
    roots = []
    for raw_root in raw_roots:
        path = Path(raw_root).expanduser().resolve()
        if not path.exists():
            raise ValueError(f"Input root does not exist: {path}")
        roots.append(path)
    if not roots:
        raise ValueError("At least one --input-root is required.")
    return roots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-root",
        action="append",
        default=[],
        help="Result root to scan. Repeat for multiple extracted archives.",
    )
    parser.add_argument(
        "--source-dataset",
        default=DEFAULT_PUBLIC_DATASET_REPO,
        help="Source dataset identifier recorded in the canonical corpus.",
    )
    parser.add_argument(
        "--osworld-repo-path",
        default=None,
        help="Optional external OSWorld checkout for example metadata enrichment.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory for canonical JSONL and summary files.",
    )
    parser.add_argument(
        "--include-non-success",
        action="store_true",
        help="Include trajectories with missing or non-positive result scores.",
    )
    parser.add_argument(
        "--allow-runtime-log-fallback",
        action="store_true",
        help="Parse runtime.log as a weak fallback when traj.jsonl is missing.",
    )
    args = parser.parse_args()

    input_roots = _parse_input_roots(args.input_root)
    metadata_lookup = load_metadata_lookup(
        Path(args.osworld_repo_path).expanduser().resolve()
        if args.osworld_repo_path
        else None
    )
    records = build_canonical_corpus(
        input_roots,
        source_dataset=args.source_dataset,
        metadata_lookup=metadata_lookup,
        success_only=not args.include_non_success,
        allow_runtime_log_fallback=args.allow_runtime_log_fallback,
    )

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_jsonl = output_dir / "osworld_public_canonical.jsonl"
    write_jsonl((record.to_dict() for record in records), output_jsonl)

    summary = summarize_canonical_records(records)
    summary_path = output_dir / "osworld_public_canonical_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Wrote canonical corpus: {output_jsonl}")
    print(f"Wrote summary: {summary_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
