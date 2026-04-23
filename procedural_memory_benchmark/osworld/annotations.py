"""Annotation schema support for OSWorld hierarchical retrieval evaluation."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from .errors import OSWorldAnnotationError
from .models import OSWorldAnnotation
from .paths import PathLike, resolve_annotations_path


SUPPORTED_LEVELS = {"l1", "l2", "both"}


class OSWorldAnnotationStore:
    """Validated collection of user-supplied OSWorld hierarchical labels."""

    def __init__(self, annotations: Sequence[OSWorldAnnotation], source_path: Optional[Path] = None):
        self.source_path = source_path
        self.annotations_by_id: Dict[str, OSWorldAnnotation] = {}
        for annotation in annotations:
            if annotation.example_id in self.annotations_by_id:
                raise OSWorldAnnotationError(f"Duplicate annotation for example_id={annotation.example_id!r}")
            self.annotations_by_id[annotation.example_id] = annotation

    def __len__(self) -> int:
        return len(self.annotations_by_id)

    def get(self, example_id: str) -> Optional[OSWorldAnnotation]:
        return self.annotations_by_id.get(example_id)

    def require(self, example_id: str) -> OSWorldAnnotation:
        annotation = self.get(example_id)
        if annotation is None:
            raise OSWorldAnnotationError(
                f"Missing OSWorld annotation for example_id={example_id!r}. "
                "Hierarchical evaluation cannot score examples without l1_label and l2_label."
            )
        return annotation

    def validate_coverage(self, example_ids: Iterable[str]) -> None:
        """Ensure labels are available for every selected example."""
        missing = [example_id for example_id in example_ids if example_id not in self.annotations_by_id]
        if missing:
            preview = ", ".join(missing[:10])
            suffix = "..." if len(missing) > 10 else ""
            raise OSWorldAnnotationError(
                f"Annotations are missing for {len(missing)} selected OSWorld examples: {preview}{suffix}. "
                "Provide a complete annotation file or evaluate a smaller annotated subset."
            )

    def relevant_ids(self, query_id: str, candidate_ids: Iterable[str], level: str) -> List[str]:
        """Return candidate IDs relevant to query_id under a label level."""
        normalized_level = normalize_level(level)
        query_annotation = self.require(query_id)
        relevant: List[str] = []

        for candidate_id in candidate_ids:
            if candidate_id == query_id:
                continue
            candidate_annotation = self.get(candidate_id)
            if candidate_annotation is None:
                continue
            if labels_match(query_annotation, candidate_annotation, normalized_level):
                relevant.append(candidate_id)

        return relevant

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_path": str(self.source_path) if self.source_path else None,
            "num_annotations": len(self.annotations_by_id),
            "example_ids": sorted(self.annotations_by_id),
        }


def normalize_level(level: str) -> str:
    normalized = level.lower()
    if normalized not in SUPPORTED_LEVELS:
        raise OSWorldAnnotationError(
            f"Unsupported OSWorld evaluation level {level!r}. Supported levels: {sorted(SUPPORTED_LEVELS)}"
        )
    return normalized


def labels_match(left: OSWorldAnnotation, right: OSWorldAnnotation, level: str) -> bool:
    normalized_level = normalize_level(level)
    if normalized_level == "l1":
        return left.l1_label == right.l1_label
    if normalized_level == "l2":
        return left.l2_label == right.l2_label
    return left.l1_label == right.l1_label and left.l2_label == right.l2_label


def load_osworld_annotations(annotations_path: Optional[PathLike] = None) -> OSWorldAnnotationStore:
    """Load annotations from JSON or CSV using the documented schema."""
    path = resolve_annotations_path(annotations_path, required=True)
    assert path is not None

    suffix = path.suffix.lower()
    if suffix == ".json":
        records = _load_json_records(path)
    elif suffix == ".csv":
        records = _load_csv_records(path)
    else:
        raise OSWorldAnnotationError(
            f"Unsupported OSWorld annotation file extension {suffix!r} for {path}. "
            "Use .json or .csv."
        )

    annotations = [_annotation_from_record(record, path, index) for index, record in enumerate(records, start=1)]
    return OSWorldAnnotationStore(annotations, source_path=path)


def _load_json_records(path: Path) -> List[Mapping[str, Any]]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except json.JSONDecodeError as exc:
        raise OSWorldAnnotationError(f"Invalid JSON annotation file {path}: {exc}") from exc

    if isinstance(data, list):
        records = data
    elif isinstance(data, dict) and isinstance(data.get("annotations"), list):
        records = data["annotations"]
    elif isinstance(data, dict):
        records = []
        for example_id, labels in data.items():
            if not isinstance(labels, Mapping):
                raise OSWorldAnnotationError(
                    f"Annotation mapping for example_id={example_id!r} must be an object in {path}."
                )
            merged = dict(labels)
            merged.setdefault("example_id", example_id)
            records.append(merged)
    else:
        raise OSWorldAnnotationError(
            f"JSON annotations must be a list, an object with 'annotations', or an ID mapping: {path}"
        )

    if not all(isinstance(record, Mapping) for record in records):
        raise OSWorldAnnotationError(f"Every JSON annotation record must be an object in {path}.")
    return list(records)


def _load_csv_records(path: Path) -> List[Mapping[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise OSWorldAnnotationError(f"CSV annotation file is missing a header row: {path}")
        return list(reader)


def _annotation_from_record(record: Mapping[str, Any], path: Path, index: int) -> OSWorldAnnotation:
    example_id = _required_nonempty_str(record, "example_id", path, index)
    l1_label = _required_nonempty_str(record, "l1_label", path, index)
    l2_label = _required_nonempty_str(record, "l2_label", path, index)
    metadata = {
        key: value
        for key, value in record.items()
        if key not in {"example_id", "l1_label", "l2_label"}
    }
    return OSWorldAnnotation(
        example_id=example_id,
        l1_label=l1_label,
        l2_label=l2_label,
        metadata=metadata,
    )


def _required_nonempty_str(record: Mapping[str, Any], key: str, path: Path, index: int) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise OSWorldAnnotationError(
            f"Annotation record {index} in {path} is missing required non-empty string field {key!r}."
        )
    return value.strip()
