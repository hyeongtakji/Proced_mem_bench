"""Leave-one-out OSWorld retrieval benchmark runner."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from .annotations import OSWorldAnnotationStore, load_osworld_annotations, normalize_level
from .errors import OSWorldAnnotationError
from .loader import OSWorldMetadataLoader
from .models import OSWorldExample, OSWorldTrajectoryArtifact
from .paths import (
    OSWORLD_ANNOTATIONS_PATH_ENV,
    PathLike,
    resolve_path_config,
)
from .retrieval import OSWorldTextBaselineRetrieval
from .trajectory_import import OSWorldTrajectoryImporter, summarize_capabilities


@dataclass(frozen=True)
class OSWorldBenchmarkResult:
    """Serializable OSWorld benchmark output."""

    system_name: str
    system_info: Dict[str, Any]
    metrics_by_level: Dict[str, Dict[str, Any]]
    query_results: List[Dict[str, Any]]
    capability_summary: Dict[str, Any]
    path_config: Dict[str, Any]
    execution_time_seconds: float
    timestamp: str
    output_path: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "system_name": self.system_name,
            "system_info": self.system_info,
            "metrics_by_level": self.metrics_by_level,
            "query_results": self.query_results,
            "capability_summary": self.capability_summary,
            "path_config": self.path_config,
            "execution_time_seconds": self.execution_time_seconds,
            "timestamp": self.timestamp,
            "output_path": self.output_path,
        }


class OSWorldBenchmarkRunner:
    """Separate OSWorld leave-one-out retrieval benchmark runner."""

    def __init__(
        self,
        examples: Sequence[OSWorldExample],
        *,
        retrieval_system: Optional[OSWorldTextBaselineRetrieval] = None,
        annotations: Optional[OSWorldAnnotationStore] = None,
        artifacts: Optional[Dict[str, OSWorldTrajectoryArtifact]] = None,
        k_values: Optional[Sequence[int]] = None,
        output_dir: Optional[PathLike] = None,
        path_config: Optional[Dict[str, Any]] = None,
    ):
        if not examples:
            raise ValueError("OSWorldBenchmarkRunner requires at least one example.")
        self.examples = list(examples)
        self.examples_by_id = {example.example_id: example for example in self.examples}
        self.artifacts = artifacts or {}
        self.annotations = annotations
        self.k_values = sorted(k_values or [1, 3, 5, 10])
        self.output_dir = Path(output_dir).expanduser().resolve() if output_dir else None
        self.path_config = path_config or {}
        self.retrieval_system = retrieval_system or OSWorldTextBaselineRetrieval(
            self.examples,
            artifacts=self.artifacts,
        )

    @classmethod
    def from_paths(
        cls,
        *,
        repo_path: Optional[PathLike] = None,
        trajectory_root: Optional[PathLike] = None,
        annotations_path: Optional[PathLike] = None,
        split_file: str = "test_all.json",
        examples_subdir: str = "examples",
        k_values: Optional[Sequence[int]] = None,
        output_dir: Optional[PathLike] = None,
    ) -> "OSWorldBenchmarkRunner":
        """Create a runner from external OSWorld paths and env vars."""
        path_config = resolve_path_config(
            repo_path=repo_path,
            trajectory_root=trajectory_root,
            annotations_path=annotations_path,
            repo_required=True,
            annotations_required=False,
        )
        loader = OSWorldMetadataLoader(
            path_config.repo_path,
            split_file=split_file,
            examples_subdir=examples_subdir,
        )
        examples = loader.get_all_examples()
        artifacts = OSWorldTrajectoryImporter(path_config.trajectory_root).import_artifacts(examples)

        annotations = None
        if path_config.annotations_path is not None or os.environ.get(OSWORLD_ANNOTATIONS_PATH_ENV):
            annotations = load_osworld_annotations(path_config.annotations_path)

        retrieval = OSWorldTextBaselineRetrieval(examples, artifacts=artifacts)
        metadata = path_config.to_dict()
        metadata.update(
            {
                "split_file": split_file,
                "examples_subdir": examples_subdir,
            }
        )
        return cls(
            examples,
            retrieval_system=retrieval,
            annotations=annotations,
            artifacts=artifacts,
            k_values=k_values,
            output_dir=output_dir,
            path_config=metadata,
        )

    def run(
        self,
        *,
        levels: Sequence[str] = ("l1", "l2", "both"),
        example_ids: Optional[Iterable[str]] = None,
        save_results: bool = True,
    ) -> OSWorldBenchmarkResult:
        """Run leave-one-out retrieval over selected annotated examples."""
        if self.annotations is None:
            raise OSWorldAnnotationError(
                "OSWorld hierarchical evaluation requires user-supplied annotations. "
                "Pass annotations=..., pass annotations_path to from_paths(), or set "
                f"{OSWORLD_ANNOTATIONS_PATH_ENV}. Metadata-only retrieval can run without annotations, "
                "but L1/L2 scoring cannot."
            )

        selected_examples = self._select_examples(example_ids)
        if len(selected_examples) < 2:
            raise ValueError("OSWorld leave-one-out evaluation requires at least two selected examples.")

        selected_ids = [example.example_id for example in selected_examples]
        selected_id_set = set(selected_ids)
        self.annotations.validate_coverage(selected_ids)

        normalized_levels = [normalize_level(level) for level in levels]
        max_k = max(self.k_values)
        query_results: List[Dict[str, Any]] = []
        metrics_for_aggregate: Dict[str, List[Dict[str, Any]]] = {
            level: [] for level in normalized_levels
        }

        start_time = time.time()
        for query_example in selected_examples:
            retrieved = self.retrieval_system.retrieve(
                query_example,
                k=max_k,
                exclude_example_ids={query_example.example_id},
                candidate_ids=selected_id_set,
            )
            retrieved_ids = [result.example_id for result in retrieved]
            per_level_metrics: Dict[str, Dict[str, Any]] = {}

            for level in normalized_levels:
                relevant_ids = self.annotations.relevant_ids(
                    query_example.example_id,
                    selected_ids,
                    level,
                )
                query_metrics = calculate_standard_ir_metrics(
                    query_id=query_example.example_id,
                    retrieved_ids=retrieved_ids,
                    relevant_ids=relevant_ids,
                    k_values=self.k_values,
                )
                per_level_metrics[level] = query_metrics
                metrics_for_aggregate[level].append(query_metrics)

            query_results.append(
                {
                    "query": query_example.to_corpus_record(),
                    "retrieved_ids": retrieved_ids,
                    "retrieved": [result.to_dict() for result in retrieved],
                    "metrics_by_level": per_level_metrics,
                }
            )

        metrics_by_level = {
            level: aggregate_standard_ir_metrics(level_metrics, self.k_values)
            for level, level_metrics in metrics_for_aggregate.items()
        }
        execution_time = time.time() - start_time
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        capability_summary = summarize_capabilities(
            selected_examples,
            self.artifacts,
            annotated_ids=selected_ids,
        )

        result = OSWorldBenchmarkResult(
            system_name=self.retrieval_system.get_system_name(),
            system_info=self.retrieval_system.get_system_info(),
            metrics_by_level=metrics_by_level,
            query_results=query_results,
            capability_summary=capability_summary,
            path_config=self.path_config,
            execution_time_seconds=execution_time,
            timestamp=timestamp,
        )

        if save_results:
            output_path = self._save_results(result)
            result = OSWorldBenchmarkResult(
                system_name=result.system_name,
                system_info=result.system_info,
                metrics_by_level=result.metrics_by_level,
                query_results=result.query_results,
                capability_summary=result.capability_summary,
                path_config=result.path_config,
                execution_time_seconds=result.execution_time_seconds,
                timestamp=result.timestamp,
                output_path=str(output_path),
            )

        return result

    def _select_examples(self, example_ids: Optional[Iterable[str]]) -> List[OSWorldExample]:
        if example_ids is None:
            return list(self.examples)

        selected: List[OSWorldExample] = []
        missing: List[str] = []
        for example_id in example_ids:
            example = self.examples_by_id.get(example_id)
            if example is None:
                missing.append(example_id)
            else:
                selected.append(example)
        if missing:
            raise ValueError(f"Unknown OSWorld example IDs requested: {', '.join(missing[:10])}")
        return selected

    def _save_results(self, result: OSWorldBenchmarkResult) -> Path:
        if self.output_dir is not None:
            results_dir = self.output_dir
            results_dir.mkdir(parents=True, exist_ok=True)
        else:
            from ..utils.paths import get_results_dir

            results_dir = get_results_dir() / "osworld"
            results_dir.mkdir(parents=True, exist_ok=True)

        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"osworld_benchmark_{result.system_name}_{timestamp}.json"
        output_path = results_dir / filename
        with output_path.open("w", encoding="utf-8") as handle:
            json.dump(result.to_dict(), handle, indent=2)
        return output_path


def calculate_standard_ir_metrics(
    *,
    query_id: str,
    retrieved_ids: Sequence[str],
    relevant_ids: Iterable[str],
    k_values: Sequence[int],
) -> Dict[str, Any]:
    """Calculate standard binary IR metrics for a single query."""
    relevant_set = set(relevant_ids)
    total_relevant = len(relevant_set)
    precision_at_k: Dict[int, float] = {}
    recall_at_k: Dict[int, float] = {}
    f1_at_k: Dict[int, float] = {}
    ndcg_at_k: Dict[int, float] = {}

    for k in k_values:
        top_k = list(retrieved_ids[:k])
        relevant_retrieved = sum(1 for item_id in top_k if item_id in relevant_set)
        precision = relevant_retrieved / k if k > 0 else 0.0
        recall = relevant_retrieved / total_relevant if total_relevant else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        precision_at_k[k] = precision
        recall_at_k[k] = recall
        f1_at_k[k] = f1
        ndcg_at_k[k] = _ndcg_at_k(top_k, relevant_set, k)

    average_precision = _average_precision(retrieved_ids, relevant_set)
    return {
        "query_id": query_id,
        "precision_at_k": precision_at_k,
        "recall_at_k": recall_at_k,
        "f1_at_k": f1_at_k,
        "ndcg_at_k": ndcg_at_k,
        "average_precision": average_precision,
        "num_retrieved": len(retrieved_ids),
        "num_relevant": total_relevant,
    }


def aggregate_standard_ir_metrics(
    query_metrics: Sequence[Dict[str, Any]],
    k_values: Sequence[int],
) -> Dict[str, Any]:
    """Average standard IR metrics across queries."""
    if not query_metrics:
        return {
            "precision_at_k": {k: 0.0 for k in k_values},
            "recall_at_k": {k: 0.0 for k in k_values},
            "f1_at_k": {k: 0.0 for k in k_values},
            "ndcg_at_k": {k: 0.0 for k in k_values},
            "map": 0.0,
            "total_queries": 0,
            "queries_with_relevance": 0,
            "mean_num_relevant": 0.0,
        }

    total = float(len(query_metrics))
    aggregate = {
        "precision_at_k": {},
        "recall_at_k": {},
        "f1_at_k": {},
        "ndcg_at_k": {},
        "map": sum(metric["average_precision"] for metric in query_metrics) / total,
        "total_queries": len(query_metrics),
        "queries_with_relevance": sum(1 for metric in query_metrics if metric["num_relevant"] > 0),
        "mean_num_relevant": sum(metric["num_relevant"] for metric in query_metrics) / total,
    }

    for k in k_values:
        aggregate["precision_at_k"][k] = sum(
            metric["precision_at_k"].get(k, 0.0) for metric in query_metrics
        ) / total
        aggregate["recall_at_k"][k] = sum(
            metric["recall_at_k"].get(k, 0.0) for metric in query_metrics
        ) / total
        aggregate["f1_at_k"][k] = sum(
            metric["f1_at_k"].get(k, 0.0) for metric in query_metrics
        ) / total
        aggregate["ndcg_at_k"][k] = sum(
            metric["ndcg_at_k"].get(k, 0.0) for metric in query_metrics
        ) / total

    return aggregate


def _average_precision(retrieved_ids: Sequence[str], relevant_set: set) -> float:
    if not relevant_set:
        return 0.0
    hits = 0
    precision_sum = 0.0
    for rank, item_id in enumerate(retrieved_ids, start=1):
        if item_id in relevant_set:
            hits += 1
            precision_sum += hits / rank
    return precision_sum / len(relevant_set)


def _ndcg_at_k(retrieved_ids: Sequence[str], relevant_set: set, k: int) -> float:
    if not relevant_set or k <= 0:
        return 0.0
    dcg = 0.0
    for index, item_id in enumerate(retrieved_ids[:k]):
        if item_id in relevant_set:
            dcg += 1.0 / _log2_rank(index)
    ideal_hits = min(len(relevant_set), k)
    idcg = sum(1.0 / _log2_rank(index) for index in range(ideal_hits))
    return dcg / idcg if idcg else 0.0


def _log2_rank(zero_based_index: int) -> float:
    import math

    return math.log2(zero_based_index + 2)
