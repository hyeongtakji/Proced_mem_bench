"""Metadata-only loader for external OSWorld checkouts."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from .errors import OSWorldMetadataError
from .models import OSWorldExample
from .paths import (
    PathLike,
    get_examples_dir,
    get_test_all_path,
    resolve_osworld_repo_path,
)


class OSWorldMetadataLoader:
    """Load OSWorld task metadata without importing OSWorld Python modules."""

    def __init__(
        self,
        repo_path: Optional[PathLike] = None,
        *,
        split_file: str = "test_all.json",
        examples_subdir: str = "examples",
    ):
        self.repo_path = resolve_osworld_repo_path(repo_path, required=True)
        self.split_file = split_file
        self.examples_subdir = examples_subdir
        self.split_path = get_test_all_path(self.repo_path, split_file)
        self.examples_dir = get_examples_dir(self.repo_path, examples_subdir)
        self._examples: Optional[List[OSWorldExample]] = None
        self._examples_by_id: Dict[str, OSWorldExample] = {}
        self._examples_by_domain: Dict[str, List[OSWorldExample]] = {}
        self._split_index: Optional[Dict[str, List[str]]] = None

    def load_split_index(self) -> Dict[str, List[str]]:
        """Load the configured OSWorld split index."""
        if self._split_index is not None:
            return self._split_index

        try:
            with self.split_path.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
        except json.JSONDecodeError as exc:
            raise OSWorldMetadataError(f"Invalid JSON in OSWorld split file {self.split_path}: {exc}") from exc

        if not isinstance(data, dict):
            raise OSWorldMetadataError(
                f"OSWorld split file must contain an object mapping domains to example IDs: {self.split_path}"
            )

        split_index: Dict[str, List[str]] = {}
        for domain, ids in data.items():
            if not isinstance(domain, str) or not domain:
                raise OSWorldMetadataError(f"OSWorld split contains invalid domain key: {domain!r}")
            if not isinstance(ids, list):
                raise OSWorldMetadataError(
                    f"OSWorld split domain {domain!r} must map to a list of example IDs."
                )
            split_index[domain] = []
            for example_id in ids:
                if not isinstance(example_id, str) or not example_id:
                    raise OSWorldMetadataError(
                        f"OSWorld split domain {domain!r} contains invalid example ID: {example_id!r}"
                    )
                split_index[domain].append(example_id)

        self._split_index = split_index
        return split_index

    def discover_domains(self) -> List[str]:
        """Discover domains from the split index and examples directory."""
        split_domains = set(self.load_split_index().keys())
        dir_domains = {
            path.name
            for path in self.examples_dir.iterdir()
            if path.is_dir()
        }
        return sorted(split_domains | dir_domains)

    def get_all_examples(self) -> List[OSWorldExample]:
        """Load and return all examples in the configured split."""
        if self._examples is None:
            self._load_examples()
        return list(self._examples or [])

    def get_examples_by_domain(self, domain: str) -> List[OSWorldExample]:
        """Return examples for a domain discovered on disk."""
        if self._examples is None:
            self._load_examples()
        return list(self._examples_by_domain.get(domain, []))

    def get_example(self, example_id: str) -> Optional[OSWorldExample]:
        """Return one example by ID, or None if absent."""
        if self._examples is None:
            self._load_examples()
        return self._examples_by_id.get(example_id)

    def get_domain_statistics(self) -> Dict[str, Any]:
        """Return counts and basic metadata statistics by domain."""
        examples = self.get_all_examples()
        by_domain = Counter(example.domain for example in examples)
        with_proxy = sum(1 for example in examples if example.proxy is True)
        fixed_ip = sum(1 for example in examples if example.fixed_ip is True)
        env_change = Counter(
            example.possibility_of_env_change or "unknown"
            for example in examples
        )
        return {
            "total_examples": len(examples),
            "domains": dict(sorted(by_domain.items())),
            "num_domains": len(by_domain),
            "with_proxy": with_proxy,
            "fixed_ip": fixed_ip,
            "possibility_of_env_change": dict(sorted(env_change.items())),
            "repo_path": str(self.repo_path),
            "split_file": self.split_file,
            "examples_subdir": self.examples_subdir,
        }

    def to_corpus_records(self) -> List[Dict[str, Any]]:
        """Return retrieval-friendly metadata records for every example."""
        return [example.to_corpus_record() for example in self.get_all_examples()]

    def _load_examples(self) -> None:
        split_index = self.load_split_index()
        examples: List[OSWorldExample] = []
        seen_ids: Set[str] = set()

        for domain, example_ids in split_index.items():
            domain_dir = self.examples_dir / domain
            if not domain_dir.exists():
                raise OSWorldMetadataError(
                    f"OSWorld split references domain {domain!r}, but directory is missing: {domain_dir}"
                )
            if not domain_dir.is_dir():
                raise OSWorldMetadataError(f"OSWorld domain path is not a directory: {domain_dir}")

            for example_id in example_ids:
                if example_id in seen_ids:
                    raise OSWorldMetadataError(f"Duplicate OSWorld example ID in split: {example_id}")
                seen_ids.add(example_id)
                metadata_path = domain_dir / f"{example_id}.json"
                examples.append(self._load_example_file(domain, example_id, metadata_path))

        self._examples = examples
        self._examples_by_id = {example.example_id: example for example in examples}
        self._examples_by_domain = {}
        for example in examples:
            self._examples_by_domain.setdefault(example.domain, []).append(example)

    def _load_example_file(self, domain: str, example_id: str, metadata_path: Path) -> OSWorldExample:
        if not metadata_path.exists():
            raise OSWorldMetadataError(
                f"OSWorld split references example {example_id!r} in domain {domain!r}, "
                f"but metadata file is missing: {metadata_path}"
            )
        if not metadata_path.is_file():
            raise OSWorldMetadataError(f"OSWorld metadata path is not a file: {metadata_path}")

        try:
            with metadata_path.open("r", encoding="utf-8") as handle:
                raw = json.load(handle)
        except json.JSONDecodeError as exc:
            raise OSWorldMetadataError(f"Invalid JSON in OSWorld metadata file {metadata_path}: {exc}") from exc

        if not isinstance(raw, dict):
            raise OSWorldMetadataError(f"OSWorld metadata file must contain an object: {metadata_path}")

        normalized_id = self._required_str(raw, "id", metadata_path)
        if normalized_id != example_id:
            raise OSWorldMetadataError(
                f"OSWorld metadata ID mismatch in {metadata_path}: split has {example_id!r}, "
                f"file has {normalized_id!r}."
            )

        related_apps = raw.get("related_apps", [])
        if not isinstance(related_apps, list):
            raise OSWorldMetadataError(f"'related_apps' must be a list in {metadata_path}")

        config = raw.get("config", [])
        if config is None:
            config = []
        if not isinstance(config, list):
            raise OSWorldMetadataError(f"'config' must be a list when present in {metadata_path}")

        evaluator = raw.get("evaluator", {})
        if not isinstance(evaluator, dict):
            raise OSWorldMetadataError(f"'evaluator' must be an object in {metadata_path}")

        known_keys = {
            "id",
            "snapshot",
            "instruction",
            "source",
            "config",
            "trajectory",
            "related_apps",
            "evaluator",
            "proxy",
            "fixed_ip",
            "possibility_of_env_change",
        }
        extra_metadata = {
            key: value
            for key, value in raw.items()
            if key not in known_keys
        }

        return OSWorldExample(
            example_id=normalized_id,
            domain=domain,
            snapshot=self._required_str(raw, "snapshot", metadata_path),
            instruction=self._required_str(raw, "instruction", metadata_path),
            source=raw.get("source"),
            config=config,
            trajectory_field_from_metadata=str(raw.get("trajectory", "")),
            related_apps=[str(app) for app in related_apps],
            evaluator=evaluator,
            proxy=self._optional_bool(raw.get("proxy"), "proxy", metadata_path),
            fixed_ip=self._optional_bool(raw.get("fixed_ip"), "fixed_ip", metadata_path),
            possibility_of_env_change=(
                str(raw["possibility_of_env_change"])
                if raw.get("possibility_of_env_change") is not None
                else None
            ),
            metadata_path=metadata_path,
            extra_metadata=extra_metadata,
        )

    @staticmethod
    def _required_str(raw: Dict[str, Any], key: str, metadata_path: Path) -> str:
        value = raw.get(key)
        if not isinstance(value, str) or not value:
            raise OSWorldMetadataError(f"Required string field {key!r} is missing or invalid in {metadata_path}")
        return value

    @staticmethod
    def _optional_bool(value: Any, key: str, metadata_path: Path) -> Optional[bool]:
        if value is None:
            return None
        if not isinstance(value, bool):
            raise OSWorldMetadataError(f"Optional bool field {key!r} is invalid in {metadata_path}: {value!r}")
        return value
