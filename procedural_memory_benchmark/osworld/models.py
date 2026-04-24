"""Typed data models for experimental OSWorld retrieval support."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


def _path_to_str(path: Optional[Path]) -> Optional[str]:
    return str(path) if path is not None else None


@dataclass(frozen=True)
class OSWorldExample:
    """Normalized metadata for one OSWorld task example."""

    example_id: str
    domain: str
    snapshot: str
    instruction: str
    source: Any
    config: List[Dict[str, Any]]
    trajectory_field_from_metadata: str
    related_apps: List[str]
    evaluator: Dict[str, Any]
    proxy: Optional[bool] = None
    fixed_ip: Optional[bool] = None
    possibility_of_env_change: Optional[str] = None
    metadata_path: Optional[Path] = None
    extra_metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "example_id": self.example_id,
            "domain": self.domain,
            "snapshot": self.snapshot,
            "instruction": self.instruction,
            "source": self.source,
            "config": self.config,
            "trajectory_field_from_metadata": self.trajectory_field_from_metadata,
            "related_apps": self.related_apps,
            "evaluator": self.evaluator,
            "proxy": self.proxy,
            "fixed_ip": self.fixed_ip,
            "possibility_of_env_change": self.possibility_of_env_change,
            "metadata_path": _path_to_str(self.metadata_path),
            "extra_metadata": self.extra_metadata,
        }

    def to_corpus_record(self) -> Dict[str, Any]:
        """Return a compact retrieval-corpus record."""
        return {
            "id": self.example_id,
            "example_id": self.example_id,
            "domain": self.domain,
            "snapshot": self.snapshot,
            "instruction": self.instruction,
            "related_apps": list(self.related_apps),
            "source": self.source,
            "metadata_path": _path_to_str(self.metadata_path),
        }


@dataclass(frozen=True)
class OSWorldTrajectoryArtifact:
    """Local artifacts discovered for an OSWorld example result directory."""

    example_id: str
    root_path: Path
    action_log_path: Optional[Path] = None
    screenshot_dir: Optional[Path] = None
    video_path: Optional[Path] = None
    metadata_path: Optional[Path] = None
    result_path: Optional[Path] = None
    runtime_log_path: Optional[Path] = None

    @property
    def has_action_log(self) -> bool:
        return self.action_log_path is not None and self.action_log_path.exists()

    @property
    def has_text_trajectory(self) -> bool:
        return self.has_action_log

    @property
    def has_screenshots(self) -> bool:
        if self.screenshot_dir is None or not self.screenshot_dir.exists():
            return False
        image_suffixes = {".png", ".jpg", ".jpeg", ".webp"}
        return any(
            path.is_file() and path.suffix.lower() in image_suffixes
            for path in self.screenshot_dir.iterdir()
        )

    @property
    def has_video(self) -> bool:
        return self.video_path is not None and self.video_path.exists()

    @property
    def has_metadata(self) -> bool:
        return self.metadata_path is not None and self.metadata_path.exists()

    def capability_flags(self, has_annotations: bool = False) -> Dict[str, bool]:
        """Return the availability flags used by retrieval and reporting."""
        return {
            "metadata": True,
            "text_trajectory": self.has_text_trajectory,
            "screenshots": self.has_screenshots,
            "video": self.has_video,
            "annotations": has_annotations,
        }

    def to_dict(self, has_annotations: bool = False) -> Dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "example_id": self.example_id,
            "root_path": str(self.root_path),
            "action_log_path": _path_to_str(self.action_log_path),
            "screenshot_dir": _path_to_str(self.screenshot_dir),
            "video_path": _path_to_str(self.video_path),
            "metadata_path": _path_to_str(self.metadata_path),
            "result_path": _path_to_str(self.result_path),
            "runtime_log_path": _path_to_str(self.runtime_log_path),
            "availability": self.capability_flags(has_annotations=has_annotations),
        }


@dataclass(frozen=True)
class OSWorldAnnotation:
    """User-supplied hierarchical labels for one OSWorld example."""

    example_id: str
    l1_label: str
    l2_label: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "example_id": self.example_id,
            "l1_label": self.l1_label,
            "l2_label": self.l2_label,
            "metadata": self.metadata,
        }


@dataclass(frozen=True)
class OSWorldProcedureStep:
    """Normalized step record for a procedural OSWorld trajectory."""

    step_id: int
    action: Optional[str] = None
    response: Optional[str] = None
    timestamp: Optional[str] = None
    reward: Optional[float] = None
    done: Optional[bool] = None
    screenshot_file: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "step_id": self.step_id,
            "action": self.action,
            "response": self.response,
            "timestamp": self.timestamp,
            "reward": self.reward,
            "done": self.done,
            "screenshot_file": self.screenshot_file,
            "metadata": self.metadata,
        }


@dataclass(frozen=True)
class OSWorldProcedureRecord:
    """Canonical procedure-centric corpus record for Proced_mem_bench."""

    example_id: str
    domain: str
    instruction: str
    source_dataset: str
    source_archive: Optional[str]
    source_result_dir: str
    trajectory_format: str
    is_success: bool
    steps: List[OSWorldProcedureStep]
    step_count: int
    artifacts: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "example_id": self.example_id,
            "domain": self.domain,
            "instruction": self.instruction,
            "source_dataset": self.source_dataset,
            "source_archive": self.source_archive,
            "source_result_dir": self.source_result_dir,
            "trajectory_format": self.trajectory_format,
            "is_success": self.is_success,
            "steps": [step.to_dict() for step in self.steps],
            "step_count": self.step_count,
            "artifacts": self.artifacts,
            "metadata": self.metadata,
        }


@dataclass(frozen=True)
class OSWorldTrajectoryQualityAssessment:
    """Structured LLM-assisted analysis for one procedural trajectory."""

    example_id: str
    quality_label: str
    procedural_richness: int
    queryability: int
    reusable_procedure_family: str
    candidate_l1_label: str
    candidate_l2_label: str
    usable_for_pmb: bool
    noise_sources: List[str] = field(default_factory=list)
    candidate_queries: List[str] = field(default_factory=list)
    rationale: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "example_id": self.example_id,
            "quality_label": self.quality_label,
            "procedural_richness": self.procedural_richness,
            "queryability": self.queryability,
            "reusable_procedure_family": self.reusable_procedure_family,
            "candidate_l1_label": self.candidate_l1_label,
            "candidate_l2_label": self.candidate_l2_label,
            "usable_for_pmb": self.usable_for_pmb,
            "noise_sources": self.noise_sources,
            "candidate_queries": self.candidate_queries,
            "rationale": self.rationale,
            "metadata": self.metadata,
        }
