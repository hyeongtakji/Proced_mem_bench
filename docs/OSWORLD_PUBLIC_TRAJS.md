# Public OSWorld Trajectory Workflow

This workflow is for a separate high-resource machine that can inspect public OSWorld trajectory archives, sample them, and convert useful subsets into a Proced_mem_bench canonical corpus.

## Install

```bash
pip install .[osworld_tools]
```

Optional environment variables for LLM-assisted analysis:

```bash
export OPENAI_API_KEY=...
export OPENAI_BASE_URL=...   # optional
export OSWORLD_LLM_MODEL=...
```

## 1. List the public trajectory dataset

This step only queries the dataset file tree and writes an inventory JSON.

```bash
python scripts/osworld/list_public_trajs.py \
  --repo-id xlangai/ubuntu_osworld_verified_trajs \
  --output-dir investigation/inventory
```

Output:

- `investigation/inventory/public_dataset_inventory.json`

## 2. Download and inspect a small sample

Start with a few zip archives. Do not mirror the entire dataset until sample inspection confirms that the contents are useful.

```bash
python scripts/osworld/sample_public_trajs.py \
  --inventory-json investigation/inventory/public_dataset_inventory.json \
  --output-dir investigation/samples \
  --limit 3
```

You can filter by archive path:

```bash
python scripts/osworld/sample_public_trajs.py \
  --inventory-json investigation/inventory/public_dataset_inventory.json \
  --output-dir investigation/samples_gpt4o \
  --pattern '*gpt-4o*.zip' \
  --limit 2
```

Outputs:

- `downloads/` downloaded zip files
- `extracted/` extracted sample archives
- `manifests/*.json` one manifest per sampled archive
- `sample_summary.json`

Each manifest records:

- candidate result directories
- detected example IDs
- domain candidates
- whether action logs, result files, runtime logs, screenshots, and videos were found

## 3. Build a PMB canonical corpus

Use one or more extracted roots as input. Provide the external OSWorld repo path if you want the canonical corpus enriched with instruction/domain metadata from the official example files.

```bash
python scripts/osworld/build_canonical_corpus.py \
  --input-root investigation/samples/extracted/archive_a \
  --input-root investigation/samples/extracted/archive_b \
  --osworld-repo-path /path/to/OSWorld \
  --output-dir investigation/canonical
```

Defaults:

- only trajectories with positive `result.txt` scores are included
- `traj.jsonl` and other JSON/JSONL action logs are preferred
- `runtime.log` is ignored unless explicitly enabled

To include weak runtime log fallback:

```bash
python scripts/osworld/build_canonical_corpus.py \
  --input-root investigation/samples/extracted/archive_a \
  --output-dir investigation/canonical_fallback \
  --allow-runtime-log-fallback
```

Outputs:

- `osworld_public_canonical.jsonl`
- `osworld_public_canonical_summary.json`

Each canonical record contains:

- `example_id`
- `domain`
- `instruction`
- `source_dataset`
- `source_archive`
- `source_result_dir`
- `trajectory_format`
- `is_success`
- `steps`
- `step_count`
- `artifacts`
- `metadata`

Each step contains:

- `step_id`
- `action`
- `response`
- `timestamp`
- `reward`
- `done`
- `screenshot_file`
- `metadata`

## 4. Run optional LLM-assisted suitability analysis

This is a qualitative aid, not the source of truth for parsing or success filtering.

```bash
python scripts/osworld/analyze_public_trajs_with_llm.py \
  --input-jsonl investigation/canonical/osworld_public_canonical.jsonl \
  --output-dir investigation/analysis \
  --max-records 20
```

Outputs:

- `trajectory_quality.jsonl`
- `procedure_clusters.jsonl`
- `trajectory_quality_summary.json`
- `queryability_report.md`

The LLM analysis estimates:

- whether a trajectory is a real solution procedure
- whether it is reusable as procedural memory
- which coarse/fine procedure family it belongs to
- candidate retrieval-style queries

## 5. Suitability checklist

The public trajectory dataset is a good Proced_mem_bench candidate if sample inspection shows:

- result directories can be mapped to stable `example_id`s
- step-level logs exist and are parseable
- success trajectories can be filtered deterministically
- enough successful trajectories remain after filtering
- multiple reusable procedure families appear across trajectories

The dataset is weak for procedural retrieval if most sampled archives only contain:

- setup-only traces
- evaluator-only traces
- screenshots without action logs
- chat/reasoning dumps without step sequences

## Notes

- Use sampled archives first. Bulk download only after sample suitability is confirmed.
- Keep deterministic parsing and success filtering separate from any LLM interpretation.
- If you plan to compare trajectory retrieval against ALFWorld-style procedure retrieval, prefer canonical records with real step logs over runtime-log fallback records.
