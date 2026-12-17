"""Run ESNAS, BO, and GA on five shared, subject-disjoint CeTI-Age folds.

Each fold holds out different test subjects and selects models using only its
remaining training and validation subjects. The three methods use the same
fold manifest and the search settings pinned in repeat_runs.py.
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import random
import statistics
import subprocess
import sys

from repeat_runs import (DEFAULT_SEED, FIELDS as REPEAT_FIELDS, METHODS,
                         PINNED_FILES, PROTOCOL, ROOT, load_json,
                         repeat_result, run_search, save_json, search_command)

sys.path.insert(0, str(ROOT / "ceti-age"))
from data import DEFAULT_DATA_ROOT, inventory  # noqa: E402


FOLDS = 5
MATCHED_CANDIDATES = 1200
MATCHED_FIT_SLOTS = MATCHED_CANDIDATES * 3
SOURCE_FILES = (*PINNED_FILES, "experiments/ceti-age/cv_runs.py")
CSV_FIELDS = ("fold", "seed", "train_subjects", "validation_subjects",
              "test_subjects", *(field for field in REPEAT_FIELDS
                                 if field not in ("repeat", "seed")))


def make_folds(groups, seed=DEFAULT_SEED):
    """Balance age groups across outer tests, then select inner validation."""
    by_age = {age: sorted(subject for subject, group in groups.items()
                          if group == age) for age in ("OA", "YA")}
    if (len(groups) != 32 or len(by_age["OA"]) != 20 or
            len(by_age["YA"]) != 12):
        raise ValueError("Expected 20 older and 12 younger participants")
    rng = random.Random(seed)
    for subjects in by_age.values():
        rng.shuffle(subjects)
    test_folds = [set() for _ in range(FOLDS)]
    for subjects in by_age.values():
        for index, subject in enumerate(subjects):
            test_folds[index % FOLDS].add(subject)

    folds = []
    for fold, test in enumerate(test_folds):
        available = {age: [subject for subject in by_age[age] if subject not in test]
                     for age in by_age}
        inner_rng = random.Random(seed + 1000 + fold)
        for subjects in available.values():
            inner_rng.shuffle(subjects)
        validation = set(available["OA"][:4] + available["YA"][:2])
        folds.append({"schema_version": 2, "seed": seed,
                      "outer_folds": FOLDS, "fold": fold,
                      "train": sorted(set(groups) - test - validation),
                      "validation": sorted(validation), "test": sorted(test)})
    if (set.union(*(set(split["test"]) for split in folds)) != set(groups) or
            sum(len(split["test"]) for split in folds) != len(groups)):
        raise ValueError("Outer folds do not test each subject exactly once")
    return folds


def metrics_from_confusion(matrix):
    """Pool out-of-fold classification counts before calculating macro F1."""
    classes = len(matrix)
    if not classes or any(len(row) != classes for row in matrix):
        raise ValueError("Expected a square confusion matrix")
    counts = [[int(value) for value in row] for row in matrix]
    if any(value < 0 for row in counts for value in row):
        raise ValueError("Negative confusion count")
    supports = [sum(row) for row in counts]
    predicted = [sum(counts[row][col] for row in range(classes))
                 for col in range(classes)]
    total = sum(supports)
    if not total:
        raise ValueError("Empty confusion matrix")
    macro_f1 = statistics.fmean(
        2 * counts[index][index] / (supports[index] + predicted[index])
        if supports[index] + predicted[index] else 0.0
        for index in range(classes))
    balanced_accuracy = statistics.fmean(
        counts[index][index] / supports[index]
        for index in range(classes) if supports[index])
    return {"segments": total,
            "accuracy": sum(counts[index][index] for index in range(classes)) / total,
            "balanced_accuracy": balanced_accuracy,
            "macro_f1": macro_f1}


def fold_result(index, seed, fold_dir, split, *, equal_candidates=False):
    """Verify shared data and collect test counts from each completed method."""
    row = repeat_result(index, seed, fold_dir)
    row["fold"] = row.pop("repeat")
    row.update({key + "_subjects": "|".join(split[key])
                for key in ("train", "validation", "test")})
    matrices = {}
    for method in METHODS:
        method_dir = fold_dir / method
        config = load_json(method_dir / "config.json")
        data = load_json(method_dir / "data.json")
        report = load_json(method_dir / "report.json")
        if equal_candidates and (config["num_evals"] != 3 or
                                 report["scheduled_fit_slots"] != MATCHED_FIT_SLOTS):
            raise ValueError(f"{method} did not schedule {MATCHED_CANDIDATES} candidates "
                             f"with three initializations in fold {index}")
        if Path(config["split_manifest"]).resolve() != (fold_dir / "split.json").resolve():
            raise ValueError(f"{method} used a different split manifest in fold {index}")
        if (Path(config["data_root"]).resolve() != DEFAULT_DATA_ROOT.resolve() or
                config["warmup"] != 3 or not data["test_contents_loaded"]):
            raise ValueError(f"{method} used unexpected data or evaluation settings in fold {index}")
        for part in ("train", "validation", "test"):
            if data[part + "_subjects"] != split[part]:
                raise ValueError(f"{method} used different {part} subjects in fold {index}")
        test = report["held_out_test"]
        if test is None or test["segments"] != data["held_out_test_segments_in_inventory"]:
            raise ValueError(f"Missing or incomplete {method} test in fold {index}")
        if set(test["by_subject"]) != set(split["test"]):
            raise ValueError(f"{method} tested different subjects in fold {index}")
        matrix = test.get("confusion_matrix")
        if matrix is None or len(matrix) != len(data["class_names"]):
            raise ValueError(f"Missing {method} confusion matrix in fold {index}")
        pooled = metrics_from_confusion(matrix)
        if (pooled["segments"] != test["segments"] or
                any(abs(pooled[key] - test["pooled"][key]) > 1e-10
                    for key in ("macro_f1", "accuracy", "balanced_accuracy"))):
            raise ValueError(f"Inconsistent {method} test counts in fold {index}")
        matrices[method] = matrix
    row["confusion_matrices"] = matrices
    return row


def write_summary(batch_dir, rows):
    pooled = {}
    for method in METHODS:
        matrices = [row["confusion_matrices"][method] for row in rows]
        if matrices:
            classes = len(matrices[0])
            combined = [[sum(matrix[i][j] for matrix in matrices)
                         for j in range(classes)] for i in range(classes)]
            pooled[method] = {"metrics": metrics_from_confusion(combined),
                              "confusion_matrix": combined}
    save_json(batch_dir / "summary.json", {
        "completed_folds": len(rows), "pooled_out_of_fold": pooled, "folds": rows})
    with (batch_dir / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows({key: row[key] for key in CSV_FIELDS} for row in rows)
    print(f"Completed {len(rows)}/{FOLDS} folds; summary: {batch_dir / 'summary.csv'}",
          flush=True)
    for method in METHODS:
        if method in pooled:
            values = [row[f"{method}_test_f1"] for row in rows]
            sd = statistics.stdev(values) if len(values) > 1 else 0.0
            print(f"  {method}: pooled out-of-fold F1="
                  f"{pooled[method]['metrics']['macro_f1']:.4f}; "
                  f"mean fold F1={statistics.mean(values):.4f}, SD={sd:.4f}; "
                  f"mean search={statistics.mean(row[f'{method}_search_seconds'] for row in rows) / 60:.1f} min",
                  flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--equal-candidates", action="store_true",
                        help="Schedule 1,200 candidates per method per fold without extra resets.")
    parser.add_argument("--output-dir", type=Path,
                        help="Batch directory; use the same path with --resume.")
    parser.add_argument("--base-seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--seed-step", type=int, default=10000)
    parser.add_argument("--max-folds", type=int,
                        help="Complete at most this many new folds now.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.seed_step < 3000 or (args.max_folds is not None and args.max_folds < 1):
        parser.error("Require seed-step >= 3000 and max-folds >= 1.")
    if args.resume and args.output_dir is None:
        parser.error("--resume requires --output-dir.")

    _, groups = inventory(DEFAULT_DATA_ROOT, "all30")
    splits = make_folds(groups)
    batch_dir = (args.output_dir or
                 ROOT / "results" / "ceti_age_cv" /
                 datetime.now().strftime("%Y%m%d_%H%M%S_%f")).resolve()
    protocol = PROTOCOL.copy()
    if args.equal_candidates:
        protocol.update(esnas_nominal_fit_slots=MATCHED_FIT_SLOTS,
                        ga_nominal_fit_slots=MATCHED_FIT_SLOTS,
                        bo_scheduled_fit_slots=MATCHED_FIT_SLOTS,
                        candidates_per_method=MATCHED_CANDIDATES, stagnation_reset=False)
    manifest = {
        "format_version": 1, "methods": list(METHODS), "protocol": protocol,
        "outer_folds": FOLDS, "folds": splits,
        "seeds": [args.base_seed + args.seed_step * i for i in range(FOLDS)],
        "python": sys.executable,
        "participants_sha256": hashlib.sha256(
            (DEFAULT_DATA_ROOT / "participants.tsv").read_bytes()).hexdigest(),
        "source_hashes": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                          for name in SOURCE_FILES},
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    print(f"Batch directory: {batch_dir}", flush=True)
    for index, split in enumerate(splits):
        fold_dir = batch_dir / f"fold_{index:02d}"
        print(f"Fold {index}: train={len(split['train'])}, "
              f"validation={len(split['validation'])}, test={len(split['test'])}; "
              f"test subjects={split['test']}", flush=True)
        if args.dry_run:
            for method in METHODS:
                print("Example command:", subprocess.list2cmdline(search_command(
                    method, manifest["seeds"][index], fold_dir / method,
                    False, fold_dir / "split.json", equal_candidates=args.equal_candidates)), flush=True)
    if args.dry_run:
        return

    if args.resume:
        saved = load_json(batch_dir / "manifest.json")
        for key in ("format_version", "methods", "protocol", "outer_folds",
                    "folds", "seeds", "python", "participants_sha256", "source_hashes"):
            if saved.get(key) != manifest[key]:
                raise ValueError(f"Cannot resume: manifest differs on {key}")
    else:
        batch_dir.mkdir(parents=True, exist_ok=False)
        save_json(batch_dir / "manifest.json", manifest)

    rows = []
    completed_now = 0
    for index, split in enumerate(splits):
        fold_dir = batch_dir / f"fold_{index:02d}"
        split_path = fold_dir / "split.json"
        if split_path.exists():
            if load_json(split_path) != split:
                raise ValueError(f"Fold {index} split manifest changed")
        else:
            fold_dir.mkdir(parents=True, exist_ok=True)
            save_json(split_path, split)
        seed = manifest["seeds"][index]
        if all((fold_dir / method / "report.json").exists() for method in METHODS):
            rows.append(fold_result(index, seed, fold_dir, split, equal_candidates=args.equal_candidates))
            continue
        if args.max_folds is not None and completed_now >= args.max_folds:
            break
        offset = index % len(METHODS)
        for method in METHODS[offset:] + METHODS[:offset]:
            run_search(method, seed, fold_dir / method, False, split_path,
                       equal_candidates=args.equal_candidates)
        rows.append(fold_result(index, seed, fold_dir, split, equal_candidates=args.equal_candidates))
        completed_now += 1
        write_summary(batch_dir, rows)
    if completed_now == 0:
        write_summary(batch_dir, rows)


if __name__ == "__main__":
    main()
