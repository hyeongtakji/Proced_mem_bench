"""Optional local trajectory/result artifact import for OSWorld."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set

from .models import OSWorldExample, OSWorldTrajectoryArtifact
from .paths import PathLike, resolve_trajectory_root


ACTION_LOG_NAMES = (
    "traj.jsonl",
    "trajectory.jsonl",
    "actions.jsonl",
    "action_log.jsonl",
    "traj.json",
    "trajectory.json",
    "actions.json",
    "action_log.json",
)
METADATA_NAMES = ("metadata.json", "args.json", "results.json", "result.json")
RESULT_NAMES = ("result.txt", "score.txt")
RUNTIME_LOG_NAMES = ("runtime.log", "run.log")
VIDEO_NAMES = ("recording.mp4", "video.mp4", "screen.mp4")
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}


class OSWorldTrajectoryImporter:
    """Discover local OSWorld result artifacts without requiring OSWorld imports."""

    def __init__(self, trajectory_root: Optional[PathLike] = None):
        self.trajectory_root = resolve_trajectory_root(trajectory_root, required=False)

    def import_artifacts(
        self,
        examples: Sequence[OSWorldExample],
    ) -> Dict[str, OSWorldTrajectoryArtifact]:
        """Return discovered artifacts keyed by example_id.

        If no trajectory root is configured, returns an empty dict. This is the
        metadata-only mode and is intentionally not an error.
        """
        if self.trajectory_root is None:
            return {}

        example_ids = {example.example_id for example in examples}
        domains_by_id = {example.example_id: example.domain for example in examples}
        candidate_dirs = self._discover_candidate_dirs(example_ids, domains_by_id)
        artifacts: Dict[str, OSWorldTrajectoryArtifact] = {}

        for example_id in sorted(example_ids):
            dirs = candidate_dirs.get(example_id, [])
            if not dirs:
                continue
            artifacts[example_id] = self._artifact_from_dir(example_id, dirs[0])

        return artifacts

    def _discover_candidate_dirs(
        self,
        example_ids: Set[str],
        domains_by_id: Dict[str, str],
    ) -> Dict[str, List[Path]]:
        assert self.trajectory_root is not None
        candidates: Dict[str, List[Path]] = {example_id: [] for example_id in example_ids}

        for example_id in example_ids:
            direct = self.trajectory_root / example_id
            if direct.is_dir():
                candidates[example_id].append(direct)

            domain = domains_by_id.get(example_id)
            if domain:
                domain_direct = self.trajectory_root / domain / example_id
                if domain_direct.is_dir():
                    candidates[example_id].append(domain_direct)

        for dirpath, dirnames, _filenames in os.walk(self.trajectory_root):
            base = Path(dirpath).name
            if base in example_ids:
                candidates[base].append(Path(dirpath))
            # Avoid descending into very large dependency/cache directories if a
            # broad result root is accidentally provided.
            dirnames[:] = [
                dirname for dirname in dirnames
                if dirname not in {".git", "__pycache__", "node_modules", ".venv", "venv"}
            ]

        deduped: Dict[str, List[Path]] = {}
        for example_id, paths in candidates.items():
            unique = sorted(set(paths), key=lambda path: (len(path.parts), str(path)))
            if unique:
                deduped[example_id] = unique
        return deduped

    def _artifact_from_dir(self, example_id: str, root_path: Path) -> OSWorldTrajectoryArtifact:
        runtime_log_path = _first_existing(root_path, RUNTIME_LOG_NAMES)
        action_log_path = _first_existing(root_path, ACTION_LOG_NAMES) or runtime_log_path
        return OSWorldTrajectoryArtifact(
            example_id=example_id,
            root_path=root_path,
            action_log_path=action_log_path,
            screenshot_dir=_find_screenshot_dir(root_path),
            video_path=_first_existing(root_path, VIDEO_NAMES, suffixes={".mp4", ".mov", ".mkv"}),
            metadata_path=_first_existing(root_path, METADATA_NAMES),
            result_path=_first_existing(root_path, RESULT_NAMES),
            runtime_log_path=runtime_log_path,
        )


def summarize_capabilities(
    examples: Sequence[OSWorldExample],
    artifacts: Dict[str, OSWorldTrajectoryArtifact],
    annotated_ids: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Summarize metadata, artifact, and annotation availability."""
    annotated = set(annotated_ids or [])
    counts = {
        "metadata_only": 0,
        "text_trajectory": 0,
        "screenshots": 0,
        "video": 0,
        "annotations": 0,
    }

    per_example: Dict[str, Dict[str, bool]] = {}
    for example in examples:
        artifact = artifacts.get(example.example_id)
        flags = (
            artifact.capability_flags(example.example_id in annotated)
            if artifact is not None
            else {
                "metadata": True,
                "text_trajectory": False,
                "screenshots": False,
                "video": False,
                "annotations": example.example_id in annotated,
            }
        )
        per_example[example.example_id] = flags
        if flags["annotations"]:
            counts["annotations"] += 1
        if flags["text_trajectory"]:
            counts["text_trajectory"] += 1
        if flags["screenshots"]:
            counts["screenshots"] += 1
        if flags["video"]:
            counts["video"] += 1
        if not flags["text_trajectory"] and not flags["screenshots"] and not flags["video"]:
            counts["metadata_only"] += 1

    return {
        "total_examples": len(examples),
        "counts": counts,
        "per_example": per_example,
    }


def extract_action_text(
    artifact: Optional[OSWorldTrajectoryArtifact],
    *,
    max_chars: int = 20000,
) -> str:
    """Extract practical action text from a discovered local artifact."""
    if artifact is None or artifact.action_log_path is None or not artifact.action_log_path.exists():
        return ""

    path = artifact.action_log_path
    try:
        if path.suffix.lower() == ".jsonl":
            text = _extract_jsonl_actions(path)
        elif path.suffix.lower() == ".json":
            text = _extract_json_actions(path)
        else:
            text = _extract_log_actions(path)
    except OSError:
        return ""

    return text[:max_chars]


def _first_existing(
    root_path: Path,
    names: Sequence[str],
    *,
    suffixes: Optional[Set[str]] = None,
) -> Optional[Path]:
    for name in names:
        path = root_path / name
        if path.is_file():
            return path
    if suffixes:
        for path in sorted(root_path.iterdir()):
            if path.is_file() and path.suffix.lower() in suffixes:
                return path
    return None


def _find_screenshot_dir(root_path: Path) -> Optional[Path]:
    for dirname in ("screenshots", "screenshot", "images", "frames"):
        path = root_path / dirname
        if path.is_dir() and _contains_image(path):
            return path
    if _contains_image(root_path):
        return root_path
    return None


def _contains_image(path: Path) -> bool:
    try:
        return any(child.is_file() and child.suffix.lower() in IMAGE_SUFFIXES for child in path.iterdir())
    except OSError:
        return False


def _extract_jsonl_actions(path: Path) -> str:
    lines: List[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                lines.append(f"Line {line_number}: {line}")
                continue
            lines.append(_format_action_record(record, line_number))
    return "\n".join(line for line in lines if line)


def _extract_json_actions(path: Path) -> str:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    if isinstance(data, list):
        records = data
    elif isinstance(data, dict):
        records = _find_json_records(data)
    else:
        records = []

    return "\n".join(
        line for index, record in enumerate(records, start=1)
        for line in [_format_action_record(record, index)]
        if line
    )


def _find_json_records(data: Dict[str, Any]) -> List[Any]:
    for key in ("trajectory", "traj", "steps", "actions", "events"):
        value = data.get(key)
        if isinstance(value, list):
            return value
    return [data]


def _extract_log_actions(path: Path) -> str:
    selected: List[str] = []
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            stripped = line.strip()
            lower = stripped.lower()
            if "step" in lower or "action" in lower or "response" in lower:
                selected.append(stripped)
    return "\n".join(selected)


def _format_action_record(record: Any, index: int) -> str:
    if not isinstance(record, dict):
        return f"Step {index}: {_stable_string(record)}"

    step = record.get("step_num") or record.get("step") or index
    action = (
        record.get("natural_language_action")
        or record.get("action")
        or record.get("command")
        or record.get("operation")
    )
    response = record.get("response") or record.get("thought") or record.get("observation")

    parts = [f"Step {step}"]
    if action is not None:
        parts.append(f"Action: {_stable_string(action)}")
    if response is not None:
        parts.append(f"Response: {_stable_string(response)}")
    if len(parts) == 1:
        parts.append(_stable_string(record))
    return " | ".join(parts)


def _stable_string(value: Any) -> str:
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    except TypeError:
        return str(value)
