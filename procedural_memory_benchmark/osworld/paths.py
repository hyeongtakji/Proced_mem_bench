"""Path resolution and validation helpers for external OSWorld checkouts."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

from .errors import OSWorldPathError


OSWORLD_REPO_PATH_ENV = "OSWORLD_REPO_PATH"
OSWORLD_TRAJECTORY_ROOT_ENV = "OSWORLD_TRAJECTORY_ROOT"
OSWORLD_ANNOTATIONS_PATH_ENV = "OSWORLD_ANNOTATIONS_PATH"


PathLike = Union[str, Path]


@dataclass(frozen=True)
class OSWorldPathConfig:
    """Resolved OSWorld path configuration for reproducible runs."""

    repo_path: Optional[Path] = None
    trajectory_root: Optional[Path] = None
    annotations_path: Optional[Path] = None

    def to_dict(self) -> dict:
        return {
            "repo_path": str(self.repo_path) if self.repo_path else None,
            "trajectory_root": str(self.trajectory_root) if self.trajectory_root else None,
            "annotations_path": str(self.annotations_path) if self.annotations_path else None,
            "repo_path_env": OSWORLD_REPO_PATH_ENV,
            "trajectory_root_env": OSWORLD_TRAJECTORY_ROOT_ENV,
            "annotations_path_env": OSWORLD_ANNOTATIONS_PATH_ENV,
        }


def _coerce_path(path: Optional[PathLike]) -> Optional[Path]:
    if path is None:
        return None
    return Path(path).expanduser().resolve()


def resolve_osworld_repo_path(
    repo_path: Optional[PathLike] = None,
    *,
    required: bool = True,
) -> Optional[Path]:
    """Resolve OSWorld repo path from explicit argument or OSWORLD_REPO_PATH."""
    resolved = _coerce_path(repo_path)
    if resolved is None:
        env_value = os.environ.get(OSWORLD_REPO_PATH_ENV)
        resolved = _coerce_path(env_value) if env_value else None

    if resolved is None:
        if required:
            raise OSWorldPathError(
                "OSWorld repo path is required. Pass repo_path=... or set "
                f"{OSWORLD_REPO_PATH_ENV} to your external OSWorld checkout."
            )
        return None

    validate_osworld_repo_path(resolved)
    return resolved


def resolve_trajectory_root(
    trajectory_root: Optional[PathLike] = None,
    *,
    required: bool = False,
) -> Optional[Path]:
    """Resolve optional local OSWorld trajectory/result root."""
    resolved = _coerce_path(trajectory_root)
    if resolved is None:
        env_value = os.environ.get(OSWORLD_TRAJECTORY_ROOT_ENV)
        resolved = _coerce_path(env_value) if env_value else None

    if resolved is None:
        if required:
            raise OSWorldPathError(
                "OSWorld trajectory root is required for artifact import. Pass "
                f"trajectory_root=... or set {OSWORLD_TRAJECTORY_ROOT_ENV}."
            )
        return None

    if not resolved.exists():
        raise OSWorldPathError(f"OSWorld trajectory root does not exist: {resolved}")
    if not resolved.is_dir():
        raise OSWorldPathError(f"OSWorld trajectory root is not a directory: {resolved}")
    return resolved


def resolve_annotations_path(
    annotations_path: Optional[PathLike] = None,
    *,
    required: bool = False,
) -> Optional[Path]:
    """Resolve optional user-supplied OSWorld annotation file path."""
    resolved = _coerce_path(annotations_path)
    if resolved is None:
        env_value = os.environ.get(OSWORLD_ANNOTATIONS_PATH_ENV)
        resolved = _coerce_path(env_value) if env_value else None

    if resolved is None:
        if required:
            raise OSWorldPathError(
                "OSWorld annotations are required for hierarchical evaluation. "
                f"Pass annotations_path=... or set {OSWORLD_ANNOTATIONS_PATH_ENV}."
            )
        return None

    if not resolved.exists():
        raise OSWorldPathError(f"OSWorld annotations file does not exist: {resolved}")
    if not resolved.is_file():
        raise OSWorldPathError(f"OSWorld annotations path is not a file: {resolved}")
    return resolved


def resolve_path_config(
    repo_path: Optional[PathLike] = None,
    trajectory_root: Optional[PathLike] = None,
    annotations_path: Optional[PathLike] = None,
    *,
    repo_required: bool = True,
    annotations_required: bool = False,
) -> OSWorldPathConfig:
    """Resolve all OSWorld paths using explicit args first, then env vars."""
    return OSWorldPathConfig(
        repo_path=resolve_osworld_repo_path(repo_path, required=repo_required),
        trajectory_root=resolve_trajectory_root(trajectory_root, required=False),
        annotations_path=resolve_annotations_path(
            annotations_path,
            required=annotations_required,
        ),
    )


def get_evaluation_examples_dir(repo_path: PathLike) -> Path:
    """Return the OSWorld evaluation_examples directory after validation."""
    repo = _coerce_path(repo_path)
    if repo is None:
        raise OSWorldPathError("repo_path cannot be None")
    evaluation_dir = repo / "evaluation_examples"
    if not evaluation_dir.exists():
        raise OSWorldPathError(
            "OSWorld checkout is missing required directory: "
            f"{evaluation_dir}. Expected an external OSWorld repo root."
        )
    if not evaluation_dir.is_dir():
        raise OSWorldPathError(f"OSWorld evaluation_examples is not a directory: {evaluation_dir}")
    return evaluation_dir


def get_test_all_path(repo_path: PathLike, split_file: str = "test_all.json") -> Path:
    """Return the requested OSWorld evaluation split path."""
    split_path = get_evaluation_examples_dir(repo_path) / split_file
    if not split_path.exists():
        raise OSWorldPathError(f"OSWorld split file is missing: {split_path}")
    if not split_path.is_file():
        raise OSWorldPathError(f"OSWorld split path is not a file: {split_path}")
    return split_path


def get_examples_dir(repo_path: PathLike, examples_subdir: str = "examples") -> Path:
    """Return the OSWorld examples directory."""
    examples_dir = get_evaluation_examples_dir(repo_path) / examples_subdir
    if not examples_dir.exists():
        raise OSWorldPathError(f"OSWorld examples directory is missing: {examples_dir}")
    if not examples_dir.is_dir():
        raise OSWorldPathError(f"OSWorld examples path is not a directory: {examples_dir}")
    return examples_dir


def validate_osworld_repo_path(repo_path: PathLike) -> Path:
    """Validate that a path looks like an OSWorld checkout with metadata files."""
    repo = _coerce_path(repo_path)
    if repo is None:
        raise OSWorldPathError("OSWorld repo path cannot be None")
    if not repo.exists():
        raise OSWorldPathError(f"OSWorld repo path does not exist: {repo}")
    if not repo.is_dir():
        raise OSWorldPathError(f"OSWorld repo path is not a directory: {repo}")
    get_test_all_path(repo)
    get_examples_dir(repo)
    return repo
