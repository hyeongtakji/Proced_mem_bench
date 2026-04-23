"""Build an OSWorld text index and run a smoke-test retrieval."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from procedural_memory_benchmark.osworld import (
    OSWorldMetadataLoader,
    OSWorldTextBaselineRetrieval,
    OSWorldTrajectoryImporter,
)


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
        "--query-id",
        default=None,
        help="Example ID to use as the query. Defaults to the first loaded example.",
    )
    parser.add_argument("--k", type=int, default=5, help="Number of results to print.")
    args = parser.parse_args()

    loader = OSWorldMetadataLoader(args.repo_path)
    examples = loader.get_all_examples()
    artifacts = OSWorldTrajectoryImporter(args.trajectory_root).import_artifacts(examples)
    retrieval = OSWorldTextBaselineRetrieval(examples, artifacts=artifacts)

    query = loader.get_example(args.query_id) if args.query_id else examples[0]
    if query is None:
        raise ValueError(f"Unknown OSWorld query example ID: {args.query_id}")

    results = retrieval.retrieve(
        query,
        k=args.k,
        exclude_example_ids={query.example_id},
    )

    print(f"Query: {query.example_id} [{query.domain}] {query.instruction}")
    for rank, result in enumerate(results, start=1):
        print(
            f"{rank}. {result.example_id} [{result.domain}] "
            f"score={result.score:.4f} instruction={result.instruction}"
        )


if __name__ == "__main__":
    main()
