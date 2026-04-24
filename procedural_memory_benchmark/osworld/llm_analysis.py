"""Optional LLM-assisted analysis for canonical OSWorld trajectories."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from .errors import OSWorldLLMAnalysisError
from .models import OSWorldTrajectoryQualityAssessment


DEFAULT_LLM_MODEL_ENV = "OSWORLD_LLM_MODEL"
DEFAULT_API_KEY_ENV = "OPENAI_API_KEY"
DEFAULT_BASE_URL_ENV = "OPENAI_BASE_URL"


def load_canonical_records(input_path: Path) -> List[Dict[str, Any]]:
    """Load canonical JSONL records."""
    records: List[Dict[str, Any]] = []
    with input_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise OSWorldLLMAnalysisError(
                    f"Invalid canonical JSONL in {input_path}:{line_number}: {exc}"
                ) from exc
            if isinstance(payload, dict):
                records.append(payload)
    return records


def select_analysis_records(
    records: Sequence[Mapping[str, Any]],
    *,
    max_records: Optional[int] = None,
    sample_strategy: str = "head",
    random_seed: int = 0,
) -> List[Dict[str, Any]]:
    """Select records to analyze."""
    selected = [dict(record) for record in records]
    if max_records is None or max_records >= len(selected):
        return selected
    if sample_strategy == "random":
        rng = random.Random(random_seed)
        return rng.sample(selected, max_records)
    return selected[:max_records]


def analyze_records_with_llm(
    records: Sequence[Mapping[str, Any]],
    *,
    model_name: str,
    max_steps: int = 25,
    max_action_chars: int = 240,
    response_format_mode: str = "auto",
) -> List[OSWorldTrajectoryQualityAssessment]:
    """Analyze canonical procedure records with an OpenAI-compatible endpoint."""
    if not model_name:
        raise OSWorldLLMAnalysisError(
            "OSWORLD_LLM_MODEL or --model is required for LLM-assisted analysis."
        )
    client = _build_openai_client()
    assessments: List[OSWorldTrajectoryQualityAssessment] = []

    for record in records:
        payload = _build_prompt_payload(record, max_steps=max_steps, max_action_chars=max_action_chars)
        raw_text = _call_llm(
            client,
            model_name=model_name,
            prompt_payload=payload,
            response_format_mode=response_format_mode,
        )
        parsed = _parse_json_response(raw_text)
        assessments.append(_assessment_from_payload(record, parsed, raw_text))

    return assessments


def build_analysis_outputs(
    assessments: Sequence[OSWorldTrajectoryQualityAssessment],
) -> Dict[str, Any]:
    """Build structured outputs and an aggregate report payload."""
    family_counts: Dict[str, int] = {}
    usable_count = 0
    quality_counts: Dict[str, int] = {}
    for assessment in assessments:
        family = assessment.reusable_procedure_family or "unlabeled"
        family_counts[family] = family_counts.get(family, 0) + 1
        quality_counts[assessment.quality_label] = quality_counts.get(assessment.quality_label, 0) + 1
        if assessment.usable_for_pmb:
            usable_count += 1

    suitable = "not_suitable_for_procedural_retrieval"
    if usable_count == len(assessments) and any(count > 1 for count in family_counts.values()):
        suitable = "usable_now"
    elif usable_count >= max(1, len(assessments) // 2):
        suitable = "usable_with_filtering"
    elif usable_count > 0:
        suitable = "usable_only_for_metadata_plus_action"

    return {
        "summary": {
            "total_assessments": len(assessments),
            "usable_for_pmb": usable_count,
            "quality_counts": dict(sorted(quality_counts.items())),
            "family_counts": dict(sorted(family_counts.items())),
            "suitability": suitable,
        },
        "assessments": [assessment.to_dict() for assessment in assessments],
    }


def write_analysis_markdown(
    analysis_payload: Mapping[str, Any],
    output_path: Path,
) -> None:
    """Write a human-readable markdown report."""
    summary = dict(analysis_payload.get("summary", {}))
    family_counts = summary.get("family_counts", {})
    quality_counts = summary.get("quality_counts", {})
    lines = [
        "# OSWorld Public Trajectory Suitability Report",
        "",
        f"- Total assessments: {summary.get('total_assessments', 0)}",
        f"- Usable for PMB: {summary.get('usable_for_pmb', 0)}",
        f"- Overall suitability: {summary.get('suitability', 'unknown')}",
        "",
        "## Quality Labels",
        "",
    ]
    for label, count in sorted(quality_counts.items()):
        lines.append(f"- `{label}`: {count}")
    lines.extend(["", "## Procedure Families", ""])
    for label, count in sorted(family_counts.items()):
        lines.append(f"- `{label}`: {count}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _build_openai_client():
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise OSWorldLLMAnalysisError(
            "openai is required for LLM-assisted trajectory analysis. "
            "Install with: pip install 'procedural-memory-benchmark[osworld_tools]'"
        ) from exc

    import os

    api_key = os.environ.get(DEFAULT_API_KEY_ENV)
    if not api_key:
        raise OSWorldLLMAnalysisError(
            f"{DEFAULT_API_KEY_ENV} must be set for LLM-assisted trajectory analysis."
        )
    base_url = os.environ.get(DEFAULT_BASE_URL_ENV)
    kwargs: Dict[str, Any] = {"api_key": api_key}
    if base_url:
        kwargs["base_url"] = base_url
    return OpenAI(**kwargs)


def _build_prompt_payload(
    record: Mapping[str, Any],
    *,
    max_steps: int,
    max_action_chars: int,
) -> Dict[str, Any]:
    steps = []
    for raw_step in list(record.get("steps", []))[:max_steps]:
        if not isinstance(raw_step, Mapping):
            continue
        steps.append(
            {
                "step_id": raw_step.get("step_id"),
                "action": _truncate_text(raw_step.get("action"), max_action_chars),
                "response": _truncate_text(raw_step.get("response"), max_action_chars),
                "done": raw_step.get("done"),
                "reward": raw_step.get("reward"),
            }
        )
    return {
        "example_id": record.get("example_id"),
        "domain": record.get("domain"),
        "instruction": record.get("instruction"),
        "step_count": record.get("step_count"),
        "trajectory_format": record.get("trajectory_format"),
        "is_success": record.get("is_success"),
        "steps": steps,
    }


def _call_llm(
    client: Any,
    *,
    model_name: str,
    prompt_payload: Mapping[str, Any],
    response_format_mode: str,
) -> str:
    system_prompt = (
        "You analyze GUI task trajectories for procedural-memory retrieval. "
        "Return one JSON object only. Judge whether the trajectory is a real "
        "solution procedure, whether it is reusable as procedural knowledge, "
        "and what coarse/fine procedure family it belongs to."
    )
    user_prompt = (
        "Analyze the following trajectory payload and return JSON with keys: "
        "quality_label, procedural_richness, queryability, reusable_procedure_family, "
        "candidate_l1_label, candidate_l2_label, usable_for_pmb, noise_sources, "
        "candidate_queries, rationale.\n\n"
        f"Payload:\n{json.dumps(prompt_payload, ensure_ascii=False, indent=2)}"
    )
    request_kwargs: Dict[str, Any] = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0,
    }
    if response_format_mode in {"auto", "json_object"}:
        request_kwargs["response_format"] = {"type": "json_object"}
    try:
        response = client.chat.completions.create(**request_kwargs)
    except Exception:
        if "response_format" in request_kwargs:
            request_kwargs.pop("response_format")
            response = client.chat.completions.create(**request_kwargs)
        else:
            raise
    content = response.choices[0].message.content
    if not content:
        raise OSWorldLLMAnalysisError("LLM endpoint returned empty content.")
    return content


def _parse_json_response(text: str) -> Dict[str, Any]:
    stripped = text.strip()
    if stripped.startswith("```"):
        parts = stripped.split("```")
        for part in parts:
            part = part.strip()
            if not part:
                continue
            if part.startswith("json"):
                part = part[4:].strip()
            try:
                return json.loads(part)
            except json.JSONDecodeError:
                continue
    try:
        return json.loads(stripped)
    except json.JSONDecodeError as exc:
        raise OSWorldLLMAnalysisError(f"LLM response was not valid JSON: {text[:400]}") from exc


def _assessment_from_payload(
    record: Mapping[str, Any],
    parsed: Mapping[str, Any],
    raw_text: str,
) -> OSWorldTrajectoryQualityAssessment:
    noise_sources = parsed.get("noise_sources") or []
    candidate_queries = parsed.get("candidate_queries") or []
    return OSWorldTrajectoryQualityAssessment(
        example_id=str(record.get("example_id", "")),
        quality_label=str(parsed.get("quality_label", "unclear")),
        procedural_richness=_bounded_int(parsed.get("procedural_richness"), minimum=1, maximum=5),
        queryability=_bounded_int(parsed.get("queryability"), minimum=1, maximum=5),
        reusable_procedure_family=str(parsed.get("reusable_procedure_family", "unknown")),
        candidate_l1_label=str(parsed.get("candidate_l1_label", "unknown")),
        candidate_l2_label=str(parsed.get("candidate_l2_label", "unknown")),
        usable_for_pmb=bool(parsed.get("usable_for_pmb", False)),
        noise_sources=[str(item) for item in noise_sources if str(item).strip()],
        candidate_queries=[str(item) for item in candidate_queries if str(item).strip()],
        rationale=str(parsed.get("rationale", "")),
        metadata={"raw_response": raw_text},
    )


def _bounded_int(value: Any, *, minimum: int, maximum: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = minimum
    return max(minimum, min(maximum, parsed))


def _truncate_text(value: Any, max_chars: int) -> Optional[str]:
    if value is None:
        return None
    text = str(value)
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3] + "..."
