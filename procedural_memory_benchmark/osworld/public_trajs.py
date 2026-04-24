"""Inspection and canonicalization helpers for public OSWorld trajectories."""

from __future__ import annotations

import ast
import fnmatch
import json
import os
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Set

from .errors import OSWorldMetadataError, OSWorldPublicDatasetError, OSWorldTrajectoryError
from .loader import OSWorldMetadataLoader
from .models import OSWorldProcedureRecord, OSWorldProcedureStep
from .trajectory_import import (
    ACTION_LOG_NAMES,
    IMAGE_SUFFIXES,
    METADATA_NAMES,
    RESULT_NAMES,
    RUNTIME_LOG_NAMES,
    VIDEO_NAMES,
)


DEFAULT_PUBLIC_DATASET_REPO = "xlangai/ubuntu_osworld_verified_trajs"
EXAMPLE_ID_PATTERN = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)
HUB_FILE_TYPE = "file"
HUB_DIR_TYPE = "directory"


def list_public_dataset_entries(
    repo_id: str = DEFAULT_PUBLIC_DATASET_REPO,
    *,
    revision: str = "main",
) -> List[Dict[str, Any]]:
    """List files in a public Hugging Face dataset repository."""
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise OSWorldPublicDatasetError(
            "huggingface_hub is required for public OSWorld trajectory inspection. "
            "Install with: pip install 'procedural-memory-benchmark[osworld_tools]'"
        ) from exc

    api = HfApi()
    try:
        tree = api.list_repo_tree(
            repo_id=repo_id,
            repo_type="dataset",
            revision=revision,
            recursive=True,
            expand=True,
        )
    except Exception as exc:
        raise OSWorldPublicDatasetError(
            f"Failed to list public dataset repository {repo_id!r}: {exc}"
        ) from exc

    entries: List[Dict[str, Any]] = []
    for item in tree:
        entry_type = HUB_DIR_TYPE
        if hasattr(item, "size"):
            entry_type = HUB_FILE_TYPE
        entries.append(
            {
                "path": getattr(item, "path", ""),
                "type": entry_type,
                "size": _json_safe_value(getattr(item, "size", None)),
                "oid": _json_safe_value(getattr(item, "oid", None)),
                "lfs": _json_safe_value(getattr(item, "lfs", None)),
                "last_commit": _json_safe_value(getattr(item, "last_commit", None)),
            }
        )
    return entries


def build_inventory_report(
    entries: Sequence[Mapping[str, Any]],
    *,
    repo_id: str,
    revision: str,
) -> Dict[str, Any]:
    """Build a JSON-serializable inventory summary from repo entries."""
    zip_files = [
        entry for entry in entries
        if entry.get("type") == HUB_FILE_TYPE and str(entry.get("path", "")).endswith(".zip")
    ]
    return {
        "repo_id": repo_id,
        "revision": revision,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_entries": len(entries),
        "total_files": sum(1 for entry in entries if entry.get("type") == HUB_FILE_TYPE),
        "total_directories": sum(1 for entry in entries if entry.get("type") == HUB_DIR_TYPE),
        "total_zip_files": len(zip_files),
        "zip_total_bytes": sum(int(entry.get("size") or 0) for entry in zip_files),
        "entries": list(entries),
    }


def select_archive_paths(
    entries: Sequence[Mapping[str, Any]],
    *,
    pattern: Optional[str] = None,
    limit: Optional[int] = None,
) -> List[str]:
    """Select zip archive paths from an inventory."""
    archive_paths = [
        str(entry["path"])
        for entry in entries
        if entry.get("type") == HUB_FILE_TYPE and str(entry.get("path", "")).endswith(".zip")
    ]
    archive_paths.sort()
    if pattern:
        archive_paths = [path for path in archive_paths if fnmatch.fnmatch(path, pattern)]
    if limit is not None:
        archive_paths = archive_paths[:limit]
    return archive_paths


def download_dataset_archives(
    repo_id: str,
    archive_paths: Sequence[str],
    *,
    output_dir: Path,
    revision: str = "main",
    force_download: bool = False,
) -> List[Path]:
    """Download selected dataset archive files to output_dir."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise OSWorldPublicDatasetError(
            "huggingface_hub is required for downloading public OSWorld trajectories. "
            "Install with: pip install 'procedural-memory-benchmark[osworld_tools]'"
        ) from exc

    output_dir.mkdir(parents=True, exist_ok=True)
    downloaded: List[Path] = []
    for archive_path in archive_paths:
        try:
            local_path = hf_hub_download(
                repo_id=repo_id,
                filename=archive_path,
                repo_type="dataset",
                revision=revision,
                local_dir=str(output_dir),
                local_dir_use_symlinks=False,
                force_download=force_download,
            )
        except Exception as exc:
            raise OSWorldPublicDatasetError(
                f"Failed to download archive {archive_path!r} from dataset {repo_id!r}: {exc}"
            ) from exc
        downloaded.append(Path(local_path).resolve())
    return downloaded


def safe_extract_zip(archive_path: Path, destination_dir: Path) -> Path:
    """Extract a zip archive after checking for path traversal."""
    destination_dir.mkdir(parents=True, exist_ok=True)
    extract_root = destination_dir / archive_path.stem
    extract_root.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(archive_path) as zip_handle:
            for member in zip_handle.infolist():
                target_path = (extract_root / member.filename).resolve()
                if not str(target_path).startswith(str(extract_root.resolve())):
                    raise OSWorldPublicDatasetError(
                        f"Unsafe zip member {member.filename!r} in archive {archive_path}"
                    )
            zip_handle.extractall(extract_root)
    except zipfile.BadZipFile as exc:
        raise OSWorldPublicDatasetError(f"Invalid zip archive: {archive_path}") from exc
    return extract_root


def inspect_archive(
    archive_path: Path,
    *,
    extracted_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Inspect a downloaded archive and its extracted contents."""
    if extracted_root is None:
        raise OSWorldPublicDatasetError("inspect_archive requires extracted_root")

    with zipfile.ZipFile(archive_path) as zip_handle:
        zip_names = sorted(zip_handle.namelist())

    candidate_dirs = find_candidate_result_dirs(extracted_root)
    example_ids: List[str] = []
    domains: Set[str] = set()
    action_logs = 0
    results = 0
    videos = 0
    screenshots = 0
    runtime_logs = 0
    metadata_files = 0

    for result_dir in candidate_dirs:
        dir_name = result_dir.name
        if EXAMPLE_ID_PATTERN.match(dir_name):
            example_ids.append(dir_name)
        parent_name = result_dir.parent.name
        if parent_name and parent_name != result_dir.name:
            domains.add(parent_name)
        if any((result_dir / name).is_file() for name in ACTION_LOG_NAMES):
            action_logs += 1
        if any((result_dir / name).is_file() for name in RESULT_NAMES):
            results += 1
        if any((result_dir / name).is_file() for name in RUNTIME_LOG_NAMES):
            runtime_logs += 1
        if any((result_dir / name).is_file() for name in METADATA_NAMES):
            metadata_files += 1
        if any((result_dir / name).is_file() for name in VIDEO_NAMES):
            videos += 1
        if any(child.is_file() and child.suffix.lower() in IMAGE_SUFFIXES for child in result_dir.iterdir()):
            screenshots += 1

    return {
        "archive_path": str(archive_path),
        "archive_size": archive_path.stat().st_size,
        "extracted_root": str(extracted_root),
        "zip_member_count": len(zip_names),
        "top_level_entries": sorted({name.split("/", 1)[0] for name in zip_names if name}),
        "candidate_result_dir_count": len(candidate_dirs),
        "candidate_result_dirs": [str(path) for path in candidate_dirs],
        "example_id_candidates": sorted(set(example_ids)),
        "domain_candidates": sorted(domains),
        "counts": {
            "action_log_dirs": action_logs,
            "result_dirs": results,
            "runtime_log_dirs": runtime_logs,
            "metadata_dirs": metadata_files,
            "video_dirs": videos,
            "screenshot_dirs": screenshots,
        },
    }


def find_candidate_result_dirs(root_path: Path) -> List[Path]:
    """Find directories that look like OSWorld result directories."""
    candidates: Set[Path] = set()
    for dirpath, dirnames, filenames in os.walk(root_path):
        dirnames[:] = [
            dirname for dirname in dirnames
            if dirname not in {".git", "__pycache__", ".venv", "venv", "node_modules"}
        ]
        current = Path(dirpath)
        filename_set = set(filenames)
        if filename_set.intersection(ACTION_LOG_NAMES):
            candidates.add(current)
        if filename_set.intersection(RESULT_NAMES):
            candidates.add(current)
        if filename_set.intersection(RUNTIME_LOG_NAMES):
            candidates.add(current)
    return sorted(candidates)


def load_metadata_lookup(repo_path: Optional[Path]) -> Dict[str, Dict[str, Any]]:
    """Load OSWorld example metadata for canonical enrichment."""
    if repo_path is None:
        return {}
    loader = OSWorldMetadataLoader(repo_path)
    lookup: Dict[str, Dict[str, Any]] = {}
    for example in loader.get_all_examples():
        lookup[example.example_id] = example.to_dict()
    return lookup


def build_canonical_corpus(
    result_roots: Sequence[Path],
    *,
    source_dataset: str,
    metadata_lookup: Optional[Mapping[str, Mapping[str, Any]]] = None,
    success_only: bool = True,
    allow_runtime_log_fallback: bool = False,
) -> List[OSWorldProcedureRecord]:
    """Build canonical PMB procedure records from result roots."""
    records: List[OSWorldProcedureRecord] = []
    metadata_lookup = metadata_lookup or {}

    for root in result_roots:
        candidate_dirs = find_candidate_result_dirs(root)
        for result_dir in candidate_dirs:
            record = build_procedure_record_from_result_dir(
                result_dir,
                source_dataset=source_dataset,
                source_archive=root.name,
                metadata_lookup=metadata_lookup,
                allow_runtime_log_fallback=allow_runtime_log_fallback,
            )
            if record is None:
                continue
            if success_only and not record.is_success:
                continue
            records.append(record)

    records.sort(key=lambda record: (record.domain, record.example_id, record.source_result_dir))
    return records


def build_procedure_record_from_result_dir(
    result_dir: Path,
    *,
    source_dataset: str,
    source_archive: Optional[str],
    metadata_lookup: Mapping[str, Mapping[str, Any]],
    allow_runtime_log_fallback: bool = False,
) -> Optional[OSWorldProcedureRecord]:
    """Build one canonical procedure record from a result directory."""
    parsed_metadata = _load_sidecar_json(result_dir)
    example_id = _infer_example_id(result_dir, parsed_metadata)
    if example_id is None:
        raise OSWorldTrajectoryError(f"Could not infer example_id from result directory: {result_dir}")

    metadata = dict(metadata_lookup.get(example_id, {}))
    domain = _infer_domain(result_dir, example_id, metadata)
    instruction = str(metadata.get("instruction") or parsed_metadata.get("instruction") or "")

    score_info = _parse_result_score(result_dir)
    action_log_path = _first_existing_file(result_dir, ACTION_LOG_NAMES)
    runtime_log_path = _first_existing_file(result_dir, RUNTIME_LOG_NAMES)
    trajectory_format = "missing"
    if action_log_path is not None:
        trajectory_format = action_log_path.suffix.lower().lstrip(".") or action_log_path.name
    elif allow_runtime_log_fallback and runtime_log_path is not None:
        action_log_path = runtime_log_path
        trajectory_format = "runtime_log_fallback"
    else:
        return None

    steps = _parse_steps_from_path(action_log_path, runtime_log_path=runtime_log_path)
    if not steps:
        return None

    artifacts = {
        "has_traj": _first_existing_file(result_dir, ACTION_LOG_NAMES) is not None,
        "has_result": _first_existing_file(result_dir, RESULT_NAMES) is not None,
        "has_runtime_log": runtime_log_path is not None,
        "has_screenshots": _result_dir_has_screenshots(result_dir),
        "has_video": _first_existing_file(result_dir, VIDEO_NAMES) is not None,
    }
    record_metadata = {
        "source_score": score_info["raw"],
        "success_score": score_info["score"],
        "metadata_lookup_available": bool(metadata),
        "sidecar_metadata": parsed_metadata,
    }
    return OSWorldProcedureRecord(
        example_id=example_id,
        domain=domain,
        instruction=instruction,
        source_dataset=source_dataset,
        source_archive=source_archive,
        source_result_dir=str(result_dir),
        trajectory_format=trajectory_format,
        is_success=score_info["is_success"],
        steps=steps,
        step_count=len(steps),
        artifacts=artifacts,
        metadata=record_metadata,
    )


def summarize_canonical_records(records: Sequence[OSWorldProcedureRecord]) -> Dict[str, Any]:
    """Summarize a canonical corpus for reporting."""
    if not records:
        return {
            "total_records": 0,
            "total_domains": 0,
            "domains": {},
            "average_steps": 0.0,
            "median_steps": 0.0,
            "min_steps": 0,
            "max_steps": 0,
            "successful_records": 0,
        }

    step_counts = sorted(record.step_count for record in records)
    midpoint = len(step_counts) // 2
    if len(step_counts) % 2 == 0:
        median_steps = (step_counts[midpoint - 1] + step_counts[midpoint]) / 2.0
    else:
        median_steps = float(step_counts[midpoint])

    domains: Dict[str, int] = {}
    for record in records:
        domains.setdefault(record.domain, 0)
        domains[record.domain] += 1

    return {
        "total_records": len(records),
        "total_domains": len(domains),
        "domains": dict(sorted(domains.items())),
        "average_steps": sum(step_counts) / float(len(step_counts)),
        "median_steps": median_steps,
        "min_steps": step_counts[0],
        "max_steps": step_counts[-1],
        "successful_records": sum(1 for record in records if record.is_success),
    }


def write_jsonl(records: Iterable[Mapping[str, Any]], output_path: Path) -> None:
    """Write mappings to JSONL."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(dict(record), ensure_ascii=False))
            handle.write("\n")


def _load_sidecar_json(result_dir: Path) -> Dict[str, Any]:
    for filename in METADATA_NAMES:
        path = result_dir / filename
        if path.is_file():
            try:
                with path.open("r", encoding="utf-8") as handle:
                    data = json.load(handle)
            except (OSError, json.JSONDecodeError):
                return {}
            if isinstance(data, dict):
                return data
    return {}


def _infer_example_id(result_dir: Path, parsed_metadata: Mapping[str, Any]) -> Optional[str]:
    for key in ("example_id", "id", "task_id"):
        value = parsed_metadata.get(key)
        if isinstance(value, str) and value:
            return value
    if EXAMPLE_ID_PATTERN.match(result_dir.name):
        return result_dir.name
    if result_dir.name:
        return result_dir.name
    return None


def _infer_domain(
    result_dir: Path,
    example_id: str,
    metadata: Mapping[str, Any],
) -> str:
    if isinstance(metadata.get("domain"), str) and metadata["domain"]:
        return str(metadata["domain"])
    for parent in result_dir.parents:
        if parent.name and parent.name != example_id and not parent.name.endswith(".zip"):
            return parent.name
    return "unknown"


def _parse_result_score(result_dir: Path) -> Dict[str, Any]:
    raw_value: Optional[str] = None
    score: Optional[float] = None
    result_path = _first_existing_file(result_dir, RESULT_NAMES)
    if result_path is not None:
        raw_value = result_path.read_text(encoding="utf-8", errors="replace").strip()
        if raw_value:
            try:
                score = float(raw_value)
            except ValueError:
                try:
                    literal = ast.literal_eval(raw_value)
                except (ValueError, SyntaxError):
                    literal = raw_value
                if isinstance(literal, bool):
                    score = 1.0 if literal else 0.0
                elif isinstance(literal, (int, float)):
                    score = float(literal)
    return {
        "raw": raw_value,
        "score": score,
        "is_success": bool(score is not None and score > 0.0),
    }


def _parse_steps_from_path(
    path: Path,
    *,
    runtime_log_path: Optional[Path] = None,
) -> List[OSWorldProcedureStep]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        return _parse_jsonl_steps(path)
    if suffix == ".json":
        return _parse_json_steps(path)
    if runtime_log_path is not None and path == runtime_log_path:
        return _parse_runtime_log_steps(path)
    return []


def _parse_jsonl_steps(path: Path) -> List[OSWorldProcedureStep]:
    steps: List[OSWorldProcedureStep] = []
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise OSWorldTrajectoryError(f"Invalid JSONL step in {path}:{line_number}: {exc}") from exc
            if not isinstance(payload, dict):
                continue
            steps.append(_step_from_mapping(payload, default_step_id=line_number))
    return steps


def _parse_json_steps(path: Path) -> List[OSWorldProcedureStep]:
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        payload = json.load(handle)
    if isinstance(payload, list):
        records = payload
    elif isinstance(payload, dict):
        records = payload.get("trajectory") or payload.get("steps") or payload.get("actions") or []
    else:
        records = []
    steps: List[OSWorldProcedureStep] = []
    for index, record in enumerate(records, start=1):
        if isinstance(record, dict):
            steps.append(_step_from_mapping(record, default_step_id=index))
    return steps


def _parse_runtime_log_steps(path: Path) -> List[OSWorldProcedureStep]:
    steps: List[OSWorldProcedureStep] = []
    step_id = 0
    pattern = re.compile(r"Step\s+(\d+):\s+(.*)")
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            match = pattern.search(line)
            if not match:
                continue
            step_id = int(match.group(1))
            steps.append(
                OSWorldProcedureStep(
                    step_id=step_id,
                    action=match.group(2).strip() or None,
                    metadata={"raw_log_line": line},
                )
            )
    return steps


def _step_from_mapping(record: Mapping[str, Any], default_step_id: int) -> OSWorldProcedureStep:
    reward_value = record.get("reward")
    reward = None
    if isinstance(reward_value, (int, float)):
        reward = float(reward_value)
    elif isinstance(reward_value, str):
        try:
            reward = float(reward_value)
        except ValueError:
            reward = None

    done_value = record.get("done")
    done = done_value if isinstance(done_value, bool) else None
    step_value = record.get("step_num") or record.get("step_id") or record.get("step")
    if isinstance(step_value, str):
        try:
            step_id = int(step_value)
        except ValueError:
            step_id = default_step_id
    elif isinstance(step_value, int):
        step_id = step_value
    else:
        step_id = default_step_id

    metadata = {
        key: value
        for key, value in record.items()
        if key not in {
            "step_num",
            "step_id",
            "step",
            "action",
            "natural_language_action",
            "response",
            "reward",
            "done",
            "action_timestamp",
            "timestamp",
            "screenshot_file",
        }
    }
    return OSWorldProcedureStep(
        step_id=step_id,
        action=_string_or_none(record.get("natural_language_action") or record.get("action")),
        response=_string_or_none(record.get("response")),
        timestamp=_string_or_none(record.get("action_timestamp") or record.get("timestamp")),
        reward=reward,
        done=done,
        screenshot_file=_string_or_none(record.get("screenshot_file")),
        metadata=metadata,
    )


def _string_or_none(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        return stripped or None
    return str(value)


def _result_dir_has_screenshots(result_dir: Path) -> bool:
    try:
        return any(
            child.is_file() and child.suffix.lower() in IMAGE_SUFFIXES
            for child in result_dir.iterdir()
        )
    except OSError:
        return False


def _first_existing_file(root_path: Path, names: Sequence[str]) -> Optional[Path]:
    for name in names:
        candidate = root_path / name
        if candidate.is_file():
            return candidate
    return None


def _json_safe_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Mapping):
        return {str(key): _json_safe_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe_value(item) for item in value]
    if hasattr(value, "__dict__"):
        return _json_safe_value(vars(value))
    return str(value)
