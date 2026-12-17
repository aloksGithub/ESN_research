"""Check subject isolation and pooled scoring in CeTI-Age cross-validation."""

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "ceti-age"))
sys.path.insert(0, str(ROOT / "ceti-age"))
from data import subject_split  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "ceti_age_cv_runs", ROOT / "experiments" / "ceti-age" / "cv_runs.py")
cv_runs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cv_runs)


class CVRunsTests(unittest.TestCase):
    def test_equal_candidate_commands_match_across_optimizers(self):
        for method in cv_runs.METHODS:
            with self.subTest(method=method):
                command = cv_runs.search_command(
                    method, 123, Path(method), False, Path("split.json"), equal_candidates=True)

                def count(option):
                    return int(command[command.index(option) + 1])

                if method == "bo":
                    candidates = 1 + count("--random-points") + count("--iterations")
                else:
                    self.assertIn("--no-stagnation-reset", command)
                    candidates = count("--population") * (1 + count("--generations"))
                    if method == "esnas":
                        candidates *= 1 + count("--bo-init") + count("--bo-iter")
                self.assertEqual(candidates, 1200)
                self.assertEqual(count("--num-evals"), 3)

    def test_all_subjects_tested_once_with_inner_validation_isolated(self):
        groups = {f"older_{i:02d}": "OA" for i in range(20)}
        groups.update({f"younger_{i:02d}": "YA" for i in range(12)})
        folds = cv_runs.make_folds(groups)
        self.assertEqual(len(folds), 5)
        all_tests = [subject for fold in folds for subject in fold["test"]]
        self.assertEqual(len(all_tests), len(set(all_tests)))
        self.assertEqual(set(all_tests), set(groups))
        with tempfile.TemporaryDirectory() as temporary:
            for fold in folds:
                train, validation, test = (set(fold[key]) for key in
                                           ("train", "validation", "test"))
                self.assertFalse(train & validation or train & test or validation & test)
                self.assertEqual(train | validation | test, set(groups))
                self.assertEqual(sum(groups[person] == "OA" for person in test), 4)
                self.assertEqual(sum(groups[person] == "OA" for person in validation), 4)
                path = Path(temporary) / f"fold_{fold['fold']}.json"
                path.write_text(json.dumps(fold), encoding="utf-8")
                self.assertEqual(subject_split(groups, path, cv_runs.DEFAULT_SEED), fold)

    def test_pooled_confusion_matches_sklearn_on_all_out_of_fold_predictions(self):
        actual = [0, 0, 1, 1, 2, 2, 2]
        predicted = [0, 1, 1, 2, 2, 0, 2]
        matrix = [[1, 1, 0], [0, 1, 1], [1, 0, 2]]
        result = cv_runs.metrics_from_confusion(matrix)
        self.assertEqual(result["segments"], len(actual))
        self.assertAlmostEqual(result["macro_f1"], f1_score(
            actual, predicted, labels=range(3), average="macro"))
        self.assertAlmostEqual(result["accuracy"], accuracy_score(actual, predicted))
        self.assertAlmostEqual(result["balanced_accuracy"],
                               balanced_accuracy_score(actual, predicted))


if __name__ == "__main__":
    unittest.main()
