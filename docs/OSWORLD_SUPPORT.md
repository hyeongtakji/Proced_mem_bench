# Experimental OSWorld Support

This fork includes experimental OSWorld support for procedural memory retrieval. OSWorld remains an external project: this package reads metadata and optional local result artifacts from a separate checkout, but it does not vendor OSWorld source code and does not import OSWorld's DesktopEnv or VM execution stack.

For public trajectory archive investigation and canonical corpus preparation on a separate high-resource machine, see [docs/OSWORLD_PUBLIC_TRAJS.md](OSWORLD_PUBLIC_TRAJS.md).

## What Works Without Extra Assets

Metadata-only mode works with only an OSWorld checkout:

```bash
export OSWORLD_REPO_PATH=/path/to/OSWorld
python examples/osworld_print_stats.py
python examples/osworld_smoke_retrieval.py --k 5
```

Metadata loading reads:

```text
evaluation_examples/test_all.json
evaluation_examples/examples/<domain>/*.json
```

Domains and examples are discovered from files on disk. The loader does not assume a fixed domain list.

If you want to inspect public OSWorld trajectory archives or use the optional LLM-assisted analysis scripts, install:

```bash
pip install .[osworld_tools]
```

## Optional Local Trajectories

If you have OSWorld run outputs, set:

```bash
export OSWORLD_TRAJECTORY_ROOT=/path/to/osworld/results
```

The importer scans practical result layouts such as:

```text
results/<action_space>/<observation_type>/<model>/<domain>/<example_id>/
results/<domain>/<example_id>/
results/<example_id>/
```

It recognizes partial artifacts:

```text
traj.jsonl, trajectory.jsonl, actions.jsonl
traj.json, trajectory.json, actions.json
runtime.log
step_*.png or screenshots/
recording.mp4
result.txt
args.json, metadata.json, results.json
```

Missing trajectory artifacts are not treated as ground truth failure. The system reports each example as metadata-only, text-trajectory available, screenshot available, video available, and annotation available.

## Retrieval Baseline

`OSWorldTextBaselineRetrieval` is a dependency-free TF-IDF cosine baseline. It indexes a text representation built from:

- instruction
- domain and snapshot
- related apps
- source
- serialized config/setup actions
- serialized evaluator metadata
- optional local action text when a trajectory log is available

It is a real baseline, not a placeholder visual or multimodal system. No screenshot embedding baseline is included because that would require explicit image models and a clear evaluation contract.

## Hierarchical Annotation Contract

OSWorld public metadata does not include the hierarchical procedural labels needed for L1/L2 retrieval evaluation. You must supply them yourself for benchmark scoring.

Supported JSON formats:

```json
{
  "annotations": [
    {
      "example_id": "example-id",
      "domain": "domain-name",
      "l1_label": "coarse-procedure",
      "l2_label": "fine-procedure"
    }
  ]
}
```

A plain JSON list of records is also supported. A JSON object mapping `example_id` to label objects is supported too.

Supported CSV columns:

```text
example_id,domain,l1_label,l2_label
```

Required fields:

- `example_id`
- `l1_label`
- `l2_label`

Optional fields, including `domain`, are retained as annotation metadata. The benchmark validates the schema eagerly and fails if selected examples are missing annotations.

A tiny synthetic format example is available at [docs/examples/osworld_annotations_sample.json](examples/osworld_annotations_sample.json). It is not OSWorld ground truth.

## Running Leave-One-Out Evaluation

```bash
export OSWORLD_REPO_PATH=/path/to/OSWorld
export OSWORLD_ANNOTATIONS_PATH=/path/to/osworld_annotations.json

python examples/osworld_benchmark_runner.py \
  --k-values 1,3,5,10 \
  --levels l1 l2 both \
  --output-dir results/osworld
```

For a quick annotated subset:

```bash
python examples/osworld_benchmark_runner.py \
  --annotations-path /path/to/osworld_annotations.json \
  --max-examples 20
```

The runner:

- performs leave-one-out retrieval
- excludes the same `example_id` from candidates
- scores L1, L2, and both-label relevance
- writes per-query retrieved IDs
- writes per-level P@k, R@k, F1@k, MAP, and NDCG
- writes path/config metadata for reproducibility

## Python API

```python
from procedural_memory_benchmark.osworld import (
    OSWorldMetadataLoader,
    OSWorldTextBaselineRetrieval,
)

loader = OSWorldMetadataLoader("/path/to/OSWorld")
examples = loader.get_all_examples()
retrieval = OSWorldTextBaselineRetrieval(examples)

query = examples[0]
results = retrieval.retrieve(query, k=5, exclude_example_ids={query.example_id})
print([result.example_id for result in results])
```

Benchmark API:

```python
from procedural_memory_benchmark.osworld import OSWorldBenchmarkRunner

runner = OSWorldBenchmarkRunner.from_paths(
    repo_path="/path/to/OSWorld",
    annotations_path="/path/to/annotations.json",
    trajectory_root="/path/to/results",  # optional
)
result = runner.run(levels=["l1", "l2", "both"])
print(result.metrics_by_level)
```

## Environment Variables

```text
OSWORLD_REPO_PATH
OSWORLD_TRAJECTORY_ROOT
OSWORLD_ANNOTATIONS_PATH
```

Explicit constructor arguments take precedence over environment variables.

## Current Limits

This support is experimental and retrieval-focused. It does not execute live OSWorld tasks, does not start VMs, and does not evaluate task success through OSWorld's environment. Full hierarchical evaluation depends on user-supplied labels, and richer procedural retrieval depends on local trajectory exports from OSWorld runs.
