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
from .llm_analysis import analyze_records_with_llm, build_analysis_outputs, load_canonical_records
from .models import (
    OSWorldAnnotation,
    OSWorldExample,
    OSWorldProcedureRecord,
    OSWorldProcedureStep,
    OSWorldTrajectoryArtifact,
    OSWorldTrajectoryQualityAssessment,
)
from .paths import (
    OSWORLD_ANNOTATIONS_PATH_ENV,
    OSWORLD_REPO_PATH_ENV,
    OSWORLD_TRAJECTORY_ROOT_ENV,
    OSWorldPathConfig,
    resolve_path_config,
)
from .public_trajs import (
    DEFAULT_PUBLIC_DATASET_REPO,
    build_canonical_corpus,
    build_inventory_report,
    find_candidate_result_dirs,
    inspect_archive,
    list_public_dataset_entries,
    load_metadata_lookup,
    safe_extract_zip,
    select_archive_paths,
    summarize_canonical_records,
)
from .retrieval import OSWorldRetrievalResult, OSWorldTextBaselineRetrieval
from .trajectory_import import OSWorldTrajectoryImporter, summarize_capabilities

__all__ = [
    "OSWORLD_ANNOTATIONS_PATH_ENV",
    "OSWORLD_REPO_PATH_ENV",
    "OSWORLD_TRAJECTORY_ROOT_ENV",
    "DEFAULT_PUBLIC_DATASET_REPO",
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
    "OSWorldProcedureRecord",
    "OSWorldProcedureStep",
    "OSWorldRetrievalResult",
    "OSWorldTextBaselineRetrieval",
    "OSWorldTrajectoryArtifact",
    "OSWorldTrajectoryQualityAssessment",
    "OSWorldTrajectoryError",
    "OSWorldTrajectoryImporter",
    "analyze_records_with_llm",
    "build_analysis_outputs",
    "build_canonical_corpus",
    "build_inventory_report",
    "find_candidate_result_dirs",
    "inspect_archive",
    "list_public_dataset_entries",
    "load_canonical_records",
    "load_metadata_lookup",
    "load_osworld_annotations",
    "resolve_path_config",
    "safe_extract_zip",
    "select_archive_paths",
    "summarize_capabilities",
    "summarize_canonical_records",
]
