"""Dependency-free text retrieval baseline for OSWorld metadata and artifacts."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Union

from .models import OSWorldExample, OSWorldTrajectoryArtifact
from .trajectory_import import extract_action_text


TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


@dataclass(frozen=True)
class OSWorldRetrievalResult:
    """One OSWorld retrieval result."""

    example_id: str
    domain: str
    instruction: str
    score: float
    document_text: str
    has_text_trajectory: bool = False
    has_screenshots: bool = False
    has_video: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "example_id": self.example_id,
            "domain": self.domain,
            "instruction": self.instruction,
            "score": self.score,
            "document_text": self.document_text,
            "availability": {
                "metadata": True,
                "text_trajectory": self.has_text_trajectory,
                "screenshots": self.has_screenshots,
                "video": self.has_video,
            },
        }


class OSWorldTextBaselineRetrieval:
    """A real metadata-first TF-IDF cosine retrieval baseline for OSWorld."""

    def __init__(
        self,
        examples: Sequence[OSWorldExample],
        *,
        artifacts: Optional[Dict[str, OSWorldTrajectoryArtifact]] = None,
        include_action_text: bool = True,
    ):
        if not examples:
            raise ValueError("OSWorldTextBaselineRetrieval requires at least one example.")
        self.examples = list(examples)
        self.examples_by_id = {example.example_id: example for example in self.examples}
        self.artifacts = artifacts or {}
        self.include_action_text = include_action_text
        self.documents_by_id = {
            example.example_id: build_osworld_text_document(
                example,
                artifact=self.artifacts.get(example.example_id),
                include_action_text=include_action_text,
            )
            for example in self.examples
        }
        self._idf: Dict[str, float] = {}
        self._doc_vectors: Dict[str, Dict[str, float]] = {}
        self._build_index()

    def retrieve(
        self,
        query: Union[str, OSWorldExample],
        k: int = 5,
        *,
        exclude_example_ids: Optional[Iterable[str]] = None,
        candidate_ids: Optional[Iterable[str]] = None,
    ) -> List[OSWorldRetrievalResult]:
        """Retrieve top-k examples using TF-IDF cosine similarity."""
        if k <= 0:
            return []

        query_text = self._query_to_text(query)
        query_vector = self._vectorize(query_text)
        excludes: Set[str] = set(exclude_example_ids or [])
        allowed: Optional[Set[str]] = set(candidate_ids) if candidate_ids is not None else None

        scored: List[OSWorldRetrievalResult] = []
        for example in self.examples:
            if example.example_id in excludes:
                continue
            if allowed is not None and example.example_id not in allowed:
                continue
            score = _dot(query_vector, self._doc_vectors[example.example_id])
            artifact = self.artifacts.get(example.example_id)
            scored.append(
                OSWorldRetrievalResult(
                    example_id=example.example_id,
                    domain=example.domain,
                    instruction=example.instruction,
                    score=score,
                    document_text=self.documents_by_id[example.example_id],
                    has_text_trajectory=bool(artifact and artifact.has_text_trajectory),
                    has_screenshots=bool(artifact and artifact.has_screenshots),
                    has_video=bool(artifact and artifact.has_video),
                )
            )

        scored.sort(key=lambda result: (-result.score, result.example_id))
        return scored[:k]

    def get_system_name(self) -> str:
        return "osworld_text_tfidf_baseline"

    def get_system_info(self) -> Dict[str, Any]:
        return {
            "method": "tfidf_cosine",
            "corpus_size": len(self.examples),
            "include_action_text": self.include_action_text,
            "num_with_text_trajectory": sum(1 for artifact in self.artifacts.values() if artifact.has_text_trajectory),
            "num_with_screenshots": sum(1 for artifact in self.artifacts.values() if artifact.has_screenshots),
            "num_with_video": sum(1 for artifact in self.artifacts.values() if artifact.has_video),
            "dependencies": [],
        }

    def _query_to_text(self, query: Union[str, OSWorldExample]) -> str:
        if isinstance(query, OSWorldExample):
            return build_osworld_text_document(
                query,
                artifact=self.artifacts.get(query.example_id),
                include_action_text=self.include_action_text,
            )
        return str(query)

    def _build_index(self) -> None:
        tokenized_docs = {
            example_id: _tokenize(document)
            for example_id, document in self.documents_by_id.items()
        }
        doc_freq: Counter[str] = Counter()
        for tokens in tokenized_docs.values():
            doc_freq.update(set(tokens))

        num_docs = len(tokenized_docs)
        self._idf = {
            term: math.log((1 + num_docs) / (1 + frequency)) + 1.0
            for term, frequency in doc_freq.items()
        }
        self._doc_vectors = {
            example_id: self._tokens_to_vector(tokens)
            for example_id, tokens in tokenized_docs.items()
        }

    def _vectorize(self, text: str) -> Dict[str, float]:
        return self._tokens_to_vector(_tokenize(text))

    def _tokens_to_vector(self, tokens: List[str]) -> Dict[str, float]:
        if not tokens:
            return {}
        counts = Counter(tokens)
        total = float(sum(counts.values()))
        vector = {
            term: (count / total) * self._idf.get(term, 0.0)
            for term, count in counts.items()
            if term in self._idf
        }
        norm = math.sqrt(sum(value * value for value in vector.values()))
        if norm == 0.0:
            return {}
        return {term: value / norm for term, value in vector.items()}


def build_osworld_text_document(
    example: OSWorldExample,
    *,
    artifact: Optional[OSWorldTrajectoryArtifact] = None,
    include_action_text: bool = True,
) -> str:
    """Build the canonical text representation used by the OSWorld baseline."""
    sections = [
        f"Instruction: {example.instruction}",
        f"Domain: {example.domain}",
        f"Snapshot: {example.snapshot}",
        f"Related apps: {', '.join(example.related_apps)}",
        f"Source: {_stable_json(example.source)}",
        f"Config/setup actions: {_stable_json(example.config)}",
        f"Evaluator summary: {_stable_json(example.evaluator)}",
    ]

    if include_action_text and artifact is not None and artifact.has_text_trajectory:
        action_text = extract_action_text(artifact)
        if action_text:
            sections.append(f"Local action trajectory: {action_text}")

    return "\n".join(sections)


def _tokenize(text: str) -> List[str]:
    return [match.group(0).lower() for match in TOKEN_RE.finditer(text)]


def _dot(left: Dict[str, float], right: Dict[str, float]) -> float:
    if not left or not right:
        return 0.0
    if len(left) > len(right):
        left, right = right, left
    return float(sum(value * right.get(term, 0.0) for term, value in left.items()))


def _stable_json(value: Any) -> str:
    try:
        return json.dumps(value, sort_keys=True, ensure_ascii=False)
    except TypeError:
        return str(value)
