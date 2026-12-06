"""Regression checks for summarizing and resuming completed CeTI-Age searches."""

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest


EXPERIMENT_DIR = Path(__file__).resolve().parents[1] / "experiments" / "ceti-age"
sys.path.insert(0, str(EXPERIMENT_DIR))
spec = importlib.util.spec_from_file_location("ceti_age_repeat_runs", EXPERIMENT_DIR / "repeat_runs.py")
repeat_runs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(repeat_runs)


class RepeatRunsTests(unittest.TestCase):
    def test_completed_bo_report_uses_segment_counts_instead_of_shapes(self):
        with tempfile.TemporaryDirectory() as temporary:
            repeat_dir = Path(temporary)
            common = {
                "task_set": "all30", "feature_set": "temporal_bins",
                "class_names": [f"task_{i}" for i in range(17)],
                "excluded_tasks": ["e", "r"],
                "train_subjects": ["train"], "validation_subjects": ["validation"],
                "test_subjects": ["test"],
                "input_columns": [f"channel_{i}" for i in range(306)],
                "train_class_counts": {"task_0": 2},
                "validation_class_counts": {"task_0": 1},
                "held_out_test_segments_in_inventory": 1,
                "feature_scale": [1.0] * 306,
            }
            progress = {"elapsed_search_seconds": 5.0,
                        "best_mean_validation_macro_f1_so_far": 0.7,
                        "scheduled_fit_slots_so_far": 3}
            for method in repeat_runs.METHODS:
                directory = repeat_dir / method
                directory.mkdir()
                data = dict(common)
                if method == "bo":
                    data.update(train_segments=720, validation_segments=216)
                else:
                    data.update(train_shape=[720, 20, 306],
                                validation_shape=[216, 20, 306])
                report = {
                    "search_seconds": 10.0,
                    "held_out_test": {"pooled": {"macro_f1": 0.7}},
                    "selection_mean_validation_macro_f1": 0.7,
                    "scheduled_fit_slots": 3,
                    "penalized_proposals": 0,
                    "timed_out_initializations": 0,
                    "search_progress": [progress], "trace": [progress],
                }
                for filename, content in (("data.json", data),
                                          ("config.json", {"seed": 123, "frames": 20,
                                                           "task_set": "all30",
                                                           "feature_set": "temporal_bins"}),
                                          ("report.json", report)):
                    (directory / filename).write_text(json.dumps(content), encoding="utf-8")
            result = repeat_runs.repeat_result(0, 123, repeat_dir)
            self.assertEqual(result["bo_test_f1"], 0.7)
            repeat_runs.write_summary(repeat_dir, [result])
            self.assertEqual(json.loads((repeat_dir / "summary.json").read_text(
                encoding="utf-8"))["completed_repeats"], 1)
            self.assertIn("bo_test_f1", (repeat_dir / "summary.csv").read_text(
                encoding="utf-8"))
            data_path = repeat_dir / "bo" / "data.json"
            data = json.loads(data_path.read_text(encoding="utf-8"))
            data["validation_segments"] = 2
            data_path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "validation shape"):
                repeat_runs.repeat_result(0, 123, repeat_dir)

if __name__ == "__main__":
    unittest.main()
