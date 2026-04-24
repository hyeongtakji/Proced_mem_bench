import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from procedural_memory_benchmark.osworld import (
    OSWorldTrajectoryQualityAssessment,
    build_analysis_outputs,
)
from procedural_memory_benchmark.osworld.public_trajs import (
    build_canonical_corpus,
    inspect_archive,
    load_metadata_lookup,
    safe_extract_zip,
    select_archive_paths,
    summarize_canonical_records,
)


EXAMPLE_ID = "123e4567-e89b-12d3-a456-426614174000"


def write_fixture_example(repo_root: Path, domain: str, example_id: str, instruction: str):
    domain_dir = repo_root / "evaluation_examples" / "examples" / domain
    domain_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "id": example_id,
        "snapshot": domain,
        "instruction": instruction,
        "source": "synthetic-test-fixture",
        "config": [{"type": "launch", "parameters": {"command": [domain]}}],
        "trajectory": f"trajectories/{example_id}",
        "related_apps": [domain],
        "evaluator": {"func": "synthetic_check"},
        "proxy": False,
        "fixed_ip": False,
        "possibility_of_env_change": "low",
    }
    (domain_dir / f"{example_id}.json").write_text(json.dumps(payload), encoding="utf-8")


def make_fixture_repo(root: Path):
    write_fixture_example(root, "chrome", EXAMPLE_ID, "Inspect browser settings and recover the password screen.")
    split_path = root / "evaluation_examples" / "test_all.json"
    split_path.parent.mkdir(parents=True, exist_ok=True)
    split_path.write_text(json.dumps({"chrome": [EXAMPLE_ID]}), encoding="utf-8")


def write_result_dir(root: Path, *, success: bool = True):
    result_dir = root / "chrome" / EXAMPLE_ID
    result_dir.mkdir(parents=True, exist_ok=True)
    traj_lines = [
        {
            "step_num": 1,
            "action": "open settings",
            "response": "settings page visible",
            "reward": 0,
            "done": False,
            "action_timestamp": "20260424@000001",
            "screenshot_file": "step_1.png",
        },
        {
            "step_num": 2,
            "action": "click passwords",
            "response": "password manager opened",
            "reward": 1,
            "done": True,
            "action_timestamp": "20260424@000002",
            "screenshot_file": "step_2.png",
        },
    ]
    with (result_dir / "traj.jsonl").open("w", encoding="utf-8") as handle:
        for record in traj_lines:
            handle.write(json.dumps(record))
            handle.write("\n")
    (result_dir / "result.txt").write_text("1.0\n" if success else "0.0\n", encoding="utf-8")
    (result_dir / "step_1.png").write_bytes(b"fake")
    return result_dir


class OSWorldPublicTrajTests(unittest.TestCase):
    def test_select_archive_paths_filters_zips(self):
        entries = [
            {"path": "a/file.txt", "type": "file", "size": 1},
            {"path": "b/sample.zip", "type": "file", "size": 2},
            {"path": "b/other.zip", "type": "file", "size": 3},
            {"path": "folder", "type": "directory", "size": None},
        ]
        selected = select_archive_paths(entries, pattern="*sample.zip", limit=5)
        self.assertEqual(selected, ["b/sample.zip"])

    def test_inspect_archive_detects_result_dirs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            archive_path = tmp_path / "sample.zip"
            with zipfile.ZipFile(archive_path, "w") as zip_handle:
                zip_handle.writestr(f"bundle/chrome/{EXAMPLE_ID}/traj.jsonl", '{"step_num": 1, "action": "x"}\n')
                zip_handle.writestr(f"bundle/chrome/{EXAMPLE_ID}/result.txt", "1.0\n")
            extracted_root = safe_extract_zip(archive_path, tmp_path / "extract")
            manifest = inspect_archive(archive_path, extracted_root=extracted_root)

            self.assertEqual(manifest["candidate_result_dir_count"], 1)
            self.assertIn(EXAMPLE_ID, manifest["example_id_candidates"])
            self.assertEqual(manifest["counts"]["action_log_dirs"], 1)

    def test_build_canonical_corpus_enriches_metadata(self):
        with tempfile.TemporaryDirectory() as repo_tmp, tempfile.TemporaryDirectory() as results_tmp:
            repo_root = Path(repo_tmp)
            results_root = Path(results_tmp)
            make_fixture_repo(repo_root)
            write_result_dir(results_root, success=True)
            write_result_dir(results_root / "failed", success=False)

            metadata_lookup = load_metadata_lookup(repo_root)
            records = build_canonical_corpus(
                [results_root, results_root / "failed"],
                source_dataset="synthetic-public-dataset",
                metadata_lookup=metadata_lookup,
                success_only=True,
            )

            self.assertEqual(len(records), 1)
            self.assertEqual(records[0].instruction, "Inspect browser settings and recover the password screen.")
            self.assertEqual(records[0].step_count, 2)
            self.assertTrue(records[0].is_success)

            summary = summarize_canonical_records(records)
            self.assertEqual(summary["domains"], {"chrome": 1})
            self.assertEqual(summary["max_steps"], 2)

    def test_build_analysis_outputs_aggregates_labels(self):
        assessments = [
            OSWorldTrajectoryQualityAssessment(
                example_id="a",
                quality_label="solution_procedure",
                procedural_richness=5,
                queryability=4,
                reusable_procedure_family="browser_settings",
                candidate_l1_label="browser",
                candidate_l2_label="settings",
                usable_for_pmb=True,
            ),
            OSWorldTrajectoryQualityAssessment(
                example_id="b",
                quality_label="solution_procedure",
                procedural_richness=4,
                queryability=4,
                reusable_procedure_family="browser_settings",
                candidate_l1_label="browser",
                candidate_l2_label="settings",
                usable_for_pmb=True,
            ),
        ]
        analysis_payload = build_analysis_outputs(assessments)
        self.assertEqual(analysis_payload["summary"]["suitability"], "usable_now")
        self.assertEqual(analysis_payload["summary"]["family_counts"]["browser_settings"], 2)


if __name__ == "__main__":
    unittest.main()
