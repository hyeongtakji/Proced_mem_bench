"""Run optional LLM-assisted suitability analysis over canonical OSWorld trajectories."""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from procedural_memory_benchmark.osworld.llm_analysis import (
    DEFAULT_LLM_MODEL_ENV,
    analyze_records_with_llm,
    build_analysis_outputs,
    load_canonical_records,
    select_analysis_records,
    write_analysis_markdown,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-jsonl",
        required=True,
        help="Canonical JSONL from build_canonical_corpus.py.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory for JSONL/JSON/markdown analysis outputs.",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get(DEFAULT_LLM_MODEL_ENV),
        help="LLM model name. Defaults to OSWORLD_LLM_MODEL.",
    )
    parser.add_argument(
        "--max-records",
        type=int,
        default=20,
        help="Maximum number of canonical records to analyze.",
    )
    parser.add_argument(
        "--sample-strategy",
        choices=["head", "random"],
        default="head",
        help="How to choose records from the input JSONL.",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=0,
        help="Random seed when sample-strategy=random.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=25,
        help="Maximum number of steps per trajectory sent to the LLM.",
    )
    parser.add_argument(
        "--max-action-chars",
        type=int,
        default=240,
        help="Maximum characters per action/response field sent to the LLM.",
    )
    parser.add_argument(
        "--response-format-mode",
        choices=["auto", "json_object", "none"],
        default="auto",
        help="How aggressively to request JSON output from the endpoint.",
    )
    args = parser.parse_args()

    records = load_canonical_records(Path(args.input_jsonl).expanduser().resolve())
    selected = select_analysis_records(
        records,
        max_records=args.max_records,
        sample_strategy=args.sample_strategy,
        random_seed=args.random_seed,
    )
    assessments = analyze_records_with_llm(
        selected,
        model_name=args.model,
        max_steps=args.max_steps,
        max_action_chars=args.max_action_chars,
        response_format_mode=args.response_format_mode,
    )
    analysis_payload = build_analysis_outputs(assessments)

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    quality_path = output_dir / "trajectory_quality.jsonl"
    quality_summary_path = output_dir / "trajectory_quality_summary.json"
    cluster_path = output_dir / "procedure_clusters.jsonl"
    report_path = output_dir / "queryability_report.md"

    with quality_path.open("w", encoding="utf-8") as handle:
        for assessment in assessments:
            handle.write(json.dumps(assessment.to_dict(), ensure_ascii=False))
            handle.write("\n")

    clusters = []
    for assessment in assessments:
        clusters.append(
            {
                "example_id": assessment.example_id,
                "reusable_procedure_family": assessment.reusable_procedure_family,
                "candidate_l1_label": assessment.candidate_l1_label,
                "candidate_l2_label": assessment.candidate_l2_label,
            }
        )
    with cluster_path.open("w", encoding="utf-8") as handle:
        for cluster in clusters:
            handle.write(json.dumps(cluster, ensure_ascii=False))
            handle.write("\n")

    quality_summary_path.write_text(json.dumps(analysis_payload, indent=2), encoding="utf-8")
    write_analysis_markdown(analysis_payload, report_path)

    print(f"Wrote assessments: {quality_path}")
    print(f"Wrote clusters: {cluster_path}")
    print(f"Wrote summary: {quality_summary_path}")
    print(f"Wrote markdown report: {report_path}")
    print(json.dumps(analysis_payload["summary"], indent=2))


if __name__ == "__main__":
    main()
