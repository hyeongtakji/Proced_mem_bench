"""Experimental OSWorld support for procedural memory retrieval.

This package intentionally does not import OSWorld itself. It works against an
external checkout through explicit paths or OSWORLD_* environment variables.
"""

from .annotations import OSWorldAnnotationStore, load_osworld_annotations
from .benchmark_runner import OSWorldBenchmarkResult, OSWorldBenchmarkRunner
from .errors import (
    OSWorldAnnotationError,
    OSWorldError,
    OSWorldMetadataError,
    OSWorldPathError,
    OSWorldTrajectoryError,
)
from .loader import OSWorldMetadataLoader
from .models import OSWorldAnnotation, OSWorldExample, OSWorldTrajectoryArtifact
from .paths import (
    OSWORLD_ANNOTATIONS_PATH_ENV,
    OSWORLD_REPO_PATH_ENV,
    OSWORLD_TRAJECTORY_ROOT_ENV,
    OSWorldPathConfig,
    resolve_path_config,
)
from .retrieval import OSWorldRetrievalResult, OSWorldTextBaselineRetrieval
from .trajectory_import import OSWorldTrajectoryImporter, summarize_capabilities

__all__ = [
    "OSWORLD_ANNOTATIONS_PATH_ENV",
    "OSWORLD_REPO_PATH_ENV",
    "OSWORLD_TRAJECTORY_ROOT_ENV",
    "OSWorldAnnotation",
    "OSWorldAnnotationError",
    "OSWorldAnnotationStore",
    "OSWorldBenchmarkResult",
    "OSWorldBenchmarkRunner",
    "OSWorldError",
    "OSWorldExample",
    "OSWorldMetadataError",
    "OSWorldMetadataLoader",
    "OSWorldPathConfig",
    "OSWorldPathError",
    "OSWorldRetrievalResult",
    "OSWorldTextBaselineRetrieval",
    "OSWorldTrajectoryArtifact",
    "OSWorldTrajectoryError",
    "OSWorldTrajectoryImporter",
    "load_osworld_annotations",
    "resolve_path_config",
    "summarize_capabilities",
]
