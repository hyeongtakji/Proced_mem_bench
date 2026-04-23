"""Load external OSWorld metadata and print domain statistics."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from procedural_memory_benchmark.osworld import OSWorldMetadataLoader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-path",
        default=None,
        help="External OSWorld checkout. Defaults to OSWORLD_REPO_PATH.",
    )
    args = parser.parse_args()

    loader = OSWorldMetadataLoader(args.repo_path)
    print(json.dumps(loader.get_domain_statistics(), indent=2))


if __name__ == "__main__":
    main()
