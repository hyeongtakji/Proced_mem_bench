import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from procedural_memory_benchmark.osworld import (
    OSWorldAnnotationError,
    OSWorldBenchmarkRunner,
    OSWorldMetadataLoader,
    OSWorldTextBaselineRetrieval,
    OSWorldTrajectoryImporter,
    load_osworld_annotations,
)


def write_fixture_example(
    repo_root: Path,
    domain: str,
    example_id: str,
    instruction: str,
    related_apps=None,
):
    related_apps = related_apps or [domain]
    domain_dir = repo_root / "evaluation_examples" / "examples" / domain
    domain_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "id": example_id,
        "snapshot": domain,
        "instruction": instruction,
        "source": "synthetic-test-fixture",
        "config": [{"type": "launch", "parameters": {"command": [domain]}}],
        "trajectory": f"trajectories/{example_id}",
        "related_apps": related_apps,
        "evaluator": {"func": "synthetic_check", "expected": {"type": "rule"}},
        "proxy": False,
        "fixed_ip": False,
        "possibility_of_env_change": "low",
    }
    (domain_dir / f"{example_id}.json").write_text(json.dumps(payload), encoding="utf-8")


def make_fixture_repo(root: Path):
    examples = {
        "chrome": {
            "ex-browser-1": "Open browser settings and find the saved password manager.",
            "ex-browser-2": "Navigate to browser saved passwords for a shopping website.",
        },
        "gimp": {
            "ex-image-1": "Crop an image canvas and export the result.",
            "ex-image-2": "Resize a picture in the image editor and save it.",
        },
    }
    split = {}
    for domain, domain_examples in examples.items():
        split[domain] = list(domain_examples)
        for example_id, instruction in domain_examples.items():
            write_fixture_example(root, domain, example_id, instruction)

    split_path = root / "evaluation_examples" / "test_all.json"
    split_path.parent.mkdir(parents=True, exist_ok=True)
    split_path.write_text(json.dumps(split), encoding="utf-8")
    return split


def write_annotations(path: Path):
    records = [
        {
            "example_id": "ex-browser-1",
            "domain": "chrome",
            "l1_label": "browser",
            "l2_label": "passwords",
        },
        {
            "example_id": "ex-browser-2",
            "domain": "chrome",
            "l1_label": "browser",
            "l2_label": "passwords",
        },
        {
            "example_id": "ex-image-1",
            "domain": "gimp",
            "l1_label": "image-editing",
            "l2_label": "crop",
        },
        {
            "example_id": "ex-image-2",
            "domain": "gimp",
            "l1_label": "image-editing",
            "l2_label": "resize",
        },
    ]
    path.write_text(json.dumps({"annotations": records}), encoding="utf-8")


class OSWorldSupportTests(unittest.TestCase):
    def test_repo_path_discovery_from_env(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            repo_root = Path(tmpdir)
            make_fixture_repo(repo_root)
            with patch.dict(os.environ, {"OSWORLD_REPO_PATH": str(repo_root)}):
                loader = OSWorldMetadataLoader()
                self.assertEqual(loader.discover_domains(), ["chrome", "gimp"])

    def test_metadata_loading_from_fixture_files(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            repo_root = Path(tmpdir)
            make_fixture_repo(repo_root)
            loader = OSWorldMetadataLoader(repo_root)

            examples = loader.get_all_examples()
            stats = loader.get_domain_statistics()
            corpus_records = loader.to_corpus_records()

            self.assertEqual(len(examples), 4)
            self.assertEqual(stats["domains"], {"chrome": 2, "gimp": 2})
            self.assertEqual(loader.get_example("ex-browser-1").domain, "chrome")
            self.assertEqual(len(loader.get_examples_by_domain("gimp")), 2)
            self.assertEqual(corpus_records[0]["source"], "synthetic-test-fixture")

    def test_annotation_schema_validation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            annotations_path = Path(tmpdir) / "annotations.json"
            write_annotations(annotations_path)
            store = load_osworld_annotations(annotations_path)

            self.assertEqual(len(store), 4)
            self.assertEqual(store.require("ex-browser-1").l2_label, "passwords")
            self.assertEqual(
                store.relevant_ids("ex-browser-1", ["ex-browser-2", "ex-image-1"], "both"),
                ["ex-browser-2"],
            )

            bad_path = Path(tmpdir) / "bad_annotations.json"
            bad_path.write_text(json.dumps([{"example_id": "missing-labels"}]), encoding="utf-8")
            with self.assertRaises(OSWorldAnnotationError):
                load_osworld_annotations(bad_path)

    def test_trajectory_import_tolerates_partial_artifacts(self):
        with tempfile.TemporaryDirectory() as repo_tmp, tempfile.TemporaryDirectory() as result_tmp:
            repo_root = Path(repo_tmp)
            make_fixture_repo(repo_root)
            loader = OSWorldMetadataLoader(repo_root)
            result_dir = Path(result_tmp) / "pyautogui" / "screenshot" / "model" / "chrome" / "ex-browser-1"
            result_dir.mkdir(parents=True)
            (result_dir / "traj.jsonl").write_text(
                json.dumps({"step_num": 1, "action": "click passwords"}) + "\n",
                encoding="utf-8",
            )
            (result_dir / "step_1.png").write_bytes(b"fake")

            artifacts = OSWorldTrajectoryImporter(result_tmp).import_artifacts(loader.get_all_examples())

            self.assertIn("ex-browser-1", artifacts)
            self.assertTrue(artifacts["ex-browser-1"].has_text_trajectory)
            self.assertTrue(artifacts["ex-browser-1"].has_screenshots)
            self.assertFalse(artifacts["ex-browser-1"].has_video)

    def test_leave_one_out_benchmark_on_synthetic_fixture(self):
        with tempfile.TemporaryDirectory() as repo_tmp, tempfile.TemporaryDirectory() as out_tmp:
            repo_root = Path(repo_tmp)
            make_fixture_repo(repo_root)
            annotations_path = Path(repo_tmp) / "annotations.json"
            write_annotations(annotations_path)

            loader = OSWorldMetadataLoader(repo_root)
            examples = loader.get_all_examples()
            annotations = load_osworld_annotations(annotations_path)
            retrieval = OSWorldTextBaselineRetrieval(examples)
            runner = OSWorldBenchmarkRunner(
                examples,
                retrieval_system=retrieval,
                annotations=annotations,
                k_values=[1, 2],
                output_dir=out_tmp,
                path_config={"repo_path": str(repo_root), "annotations_path": str(annotations_path)},
            )

            result = runner.run(levels=["l1", "l2", "both"], save_results=True)

            self.assertEqual(result.metrics_by_level["l1"]["total_queries"], 4)
            self.assertEqual(len(result.query_results), 4)
            self.assertTrue(result.output_path)
            self.assertTrue(Path(result.output_path).exists())
            self.assertIn("retrieved_ids", result.query_results[0])

    def test_root_package_import_without_osworld_configured(self):
        with patch.dict(os.environ, {}, clear=True):
            import procedural_memory_benchmark as package
            from procedural_memory_benchmark import (
                AgentInstructEmbeddingRetrieval,
                BenchmarkRunner,
                RetrievalSystem,
            )

            self.assertEqual(package.__version__, "0.1.0")
            self.assertTrue(RetrievalSystem)
            self.assertTrue(AgentInstructEmbeddingRetrieval)
            self.assertTrue(BenchmarkRunner)


if __name__ == "__main__":
    unittest.main()
