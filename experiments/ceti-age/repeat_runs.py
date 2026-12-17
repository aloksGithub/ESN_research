"""Run ESNAS, BO, and GA CeTI-Age searches with distinct search seeds.

Use --max-repeats 1 for the full-budget pilot, then --resume the same output
directory to complete the planned batch. Full runs use 20 ESNAS workers and
are intended for the larger experiment machine.
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys

from compare_runs import at_time, progress_points


ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_DIR = Path(__file__).resolve().parent
DEFAULT_SEED = 1234123123
METHODS = ("esnas", "bo", "ga")
PROTOCOL = {"task_set": "all30", "feature_set": "temporal_bins", "frames": 20,
            "esnas_nominal_fit_slots": 3300, "bo_scheduled_fit_slots": 900,
            "ga_nominal_fit_slots": 1800}
PINNED_FILES = ("ceti-age/data.py", "ceti-age/search.py", "ceti-age/metrics.py",
                "ceti-age/ga_search.py", "ceti/models.py",
                "experiments/ceti-age/esnas.py", "experiments/ceti-age/bo.py",
                "experiments/ceti-age/ga.py", "experiments/ceti-age/compare_runs.py",
                "experiments/ceti-age/repeat_runs.py", "src/algorithms/ESN_GA_BO.py",
                "src/algorithms/ESN_GA.py", "src/algorithms/GA_Base.py",
                "src/parallel_processing.py")
FIELDS = ("repeat", "seed", "esnas_test_f1", "bo_test_f1", "ga_test_f1",
          "esnas_minus_bo_test_f1", "esnas_minus_ga_test_f1", "ga_minus_bo_test_f1",
          "esnas_selection_validation_f1", "bo_selection_validation_f1",
          "ga_selection_validation_f1", "esnas_search_seconds", "bo_search_seconds",
          "ga_search_seconds", "esnas_fit_slots", "bo_fit_slots", "ga_fit_slots",
          "shared_search_seconds", "esnas_validation_at_shared_time",
          "bo_validation_at_shared_time", "ga_validation_at_shared_time",
          "esnas_penalized_proposals", "bo_timed_out_initializations",
          "ga_penalized_proposals")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def search_command(method, seed, directory, smoke_test, split_manifest=None, *,
                   equal_candidates=False):
    script = EXPERIMENT_DIR / f"{method}.py"
    command = [sys.executable, str(script), "--task-set", "all30",
               "--feature-set", "temporal_bins", "--frames", "20",
               "--warmup", "3", "--seed", str(seed),
               "--output-dir", str(directory)]
    if split_manifest is not None:
        command += ["--split-manifest", str(split_manifest)]
    if method == "esnas":
        command += ["--population", "20", "--generations", "11" if equal_candidates else "10",
                    "--bo-init", "0",
                    "--bo-iter", "4", "--num-evals", "3", "--n-jobs", "20",
                    "--timeout", "60", "--memory-limit", "320",
                    "--min-nodes", "1", "--max-nodes", "2"]
    elif method == "bo":
        # One fixed probe plus the random points form the initial BO design.
        command += ["--random-points", "39" if equal_candidates else "9",
                    "--iterations", "1160" if equal_candidates else "290",
                    "--num-evals", "3", "--n-jobs", "3", "--timeout", "60",
                    "--min-units", "32", "--max-units", "512"]
    elif method == "ga":
        command += ["--population", "40" if equal_candidates else "20", "--generations", "29",
                    "--num-evals", "3", "--n-jobs", "20", "--timeout", "60",
                    "--memory-limit", "320", "--min-nodes", "1", "--max-nodes", "2"]
    else:
        raise ValueError(f"Unknown method: {method}")
    command += ["--smoke-test", "--no-evaluate-test"] if smoke_test else ["--evaluate-test"]
    if equal_candidates and method in ("esnas", "ga"):
        command.append("--no-stagnation-reset")
    return command


def run_search(method, seed, directory, smoke_test, split_manifest=None, *,
               equal_candidates=False):
    command = search_command(method, seed, directory, smoke_test, split_manifest,
                             equal_candidates=equal_candidates)
    directory.parent.mkdir(parents=True, exist_ok=True)
    if directory.exists():
        if (directory / "report.json").exists():
            print(f"Reusing completed {method} run: {directory}", flush=True)
            return
        raise RuntimeError(f"Incomplete {method} directory requires inspection: {directory}")
    print("Running:", subprocess.list2cmdline(command), flush=True)
    log_path = directory.parent / f"{method}.log"
    with log_path.open("w", encoding="utf-8") as log:
        with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True,
                              encoding="utf-8", errors="replace", bufsize=1) as process:
            try:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()
                code = process.wait()
            except KeyboardInterrupt:
                process.terminate()
                process.wait()
                raise
    if code != 0 or not (directory / "report.json").exists():
        raise RuntimeError(f"{method} failed (exit {code}); inspect {log_path}")


def repeat_result(index, seed, repeat_dir):
    reports = {method: load_json(repeat_dir / method / "report.json")
               for method in METHODS}
    configs = {method: load_json(repeat_dir / method / "config.json")
               for method in reports}
    data = {method: load_json(repeat_dir / method / "data.json")
            for method in reports}
    for method in reports:
        config, summary = configs[method], data[method]
        if (config["seed"] != seed or config["frames"] != 20 or
                config["task_set"] != "all30" or config["feature_set"] != "temporal_bins" or
                summary["task_set"] != "all30" or
                summary["feature_set"] != "temporal_bins" or
                len(summary["class_names"]) != 17):
            raise ValueError(f"Unexpected {method} configuration in {repeat_dir}")
    for field in ("class_names", "excluded_tasks", "train_subjects",
                  "validation_subjects", "test_subjects", "input_columns",
                  "train_class_counts", "validation_class_counts",
                  "held_out_test_segments_in_inventory", "feature_scale"):
        if any(data["esnas"][field] != data[method][field] for method in METHODS[1:]):
            raise ValueError(f"Methods differ on {field} in {repeat_dir}")
    for split in ("train", "validation"):
        shapes = {}
        for method in METHODS:
            summary = data[method]
            frames = configs[method]["frames"]
            if f"{split}_shape" in summary:
                shape = summary[f"{split}_shape"]
                if len(shape) == 3:
                    shapes[method] = tuple(shape)
                elif len(shape) == 2 and shape[0] % frames == 0:
                    shapes[method] = (shape[0] // frames, frames, shape[1])
                else:
                    raise ValueError(f"Unexpected {method} {split} shape: {shape}")
            else:
                shapes[method] = (summary[f"{split}_segments"], frames,
                                  len(summary["input_columns"]))
        if len(set(shapes.values())) != 1:
            raise ValueError(f"Methods differ on {split} shape in {repeat_dir}: {shapes}")
    shared = min(reports[method]["search_seconds"] for method in METHODS)
    row = {"repeat": index, "seed": seed, "shared_search_seconds": shared}
    for method in METHODS:
        report = reports[method]
        test = report["held_out_test"]
        row[f"{method}_test_f1"] = test["pooled"]["macro_f1"] if test else None
        row[f"{method}_selection_validation_f1"] = report["selection_mean_validation_macro_f1"]
        row[f"{method}_search_seconds"] = report["search_seconds"]
        row[f"{method}_fit_slots"] = report["scheduled_fit_slots"]
        points = progress_points(method.upper(), report)
        point = at_time(points, shared)
        row[f"{method}_validation_at_shared_time"] = point[1] if point else None
    for left, right in (("esnas", "bo"), ("esnas", "ga"), ("ga", "bo")):
        left_f1, right_f1 = row[f"{left}_test_f1"], row[f"{right}_test_f1"]
        row[f"{left}_minus_{right}_test_f1"] = (
            left_f1 - right_f1 if left_f1 is not None and right_f1 is not None else None)
    row["esnas_penalized_proposals"] = reports["esnas"]["penalized_proposals"]
    row["bo_timed_out_initializations"] = reports["bo"]["timed_out_initializations"]
    row["ga_penalized_proposals"] = reports["ga"]["penalized_proposals"]
    return row


def write_summary(batch_dir, rows):
    save_json(batch_dir / "summary.json", {"completed_repeats": len(rows), "runs": rows})
    with (batch_dir / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    if not rows:
        return
    print(f"Completed {len(rows)} repeats; summary: {batch_dir / 'summary.csv'}", flush=True)
    for key in ("esnas_test_f1", "bo_test_f1", "ga_test_f1",
                "esnas_minus_bo_test_f1", "esnas_minus_ga_test_f1", "ga_minus_bo_test_f1"):
        values = [row[key] for row in rows if row[key] is not None]
        if values:
            spread = statistics.stdev(values) if len(values) > 1 else 0.0
            print(f"  {key}: mean={statistics.mean(values):.4f}, SD={spread:.4f}", flush=True)
    for method in METHODS:
        print(f"  {method} mean search time: "
              f"{statistics.mean(row[f'{method}_search_seconds'] for row in rows) / 60:.1f} min",
              flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=10,
                        help="Planned number of three-method repeats (default: 10).")
    parser.add_argument("--base-seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--seed-step", type=int, default=10000,
                        help="Keep at least 3000 apart to avoid overlap among three fit seeds.")
    parser.add_argument("--output-dir", type=Path,
                        help="Batch directory; use the same path with --resume.")
    parser.add_argument("--max-repeats", "--max-pairs", dest="max_repeats", type=int,
                        help="Run at most this many repeats now; use 1 for the full-budget pilot.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke-test", action="store_true",
                        help="Use all three scripts' bounded smoke modes without test evaluation.")
    args = parser.parse_args()
    if args.repeats < 1 or args.seed_step < 3000 or (args.max_repeats is not None and args.max_repeats < 1):
        parser.error("Require repeats >= 1, seed-step >= 3000, and max-repeats >= 1.")
    if args.resume and args.output_dir is None:
        parser.error("--resume requires --output-dir.")
    batch_dir = args.output_dir or (ROOT / "results" / "ceti_age_repeats" /
                                    datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    batch_dir = batch_dir.resolve()
    manifest = {"format_version": 2, "methods": list(METHODS), "protocol": PROTOCOL,
                "repeats": args.repeats,
                "base_seed": args.base_seed, "seed_step": args.seed_step,
                "seeds": [args.base_seed + args.seed_step * i for i in range(args.repeats)],
                "smoke_test": args.smoke_test,
                "python": sys.executable,
                "source_hashes": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                                  for name in PINNED_FILES},
                "created_utc": datetime.now(timezone.utc).isoformat()}
    print(f"Batch directory: {batch_dir}", flush=True)
    print(f"Protocol: {PROTOCOL}; seeds: {manifest['seeds']}", flush=True)
    if args.dry_run:
        first_repeat = batch_dir / f"repeat_00_seed_{manifest['seeds'][0]}"
        for method in METHODS:
            print("Example command:", subprocess.list2cmdline(search_command(
                method, manifest["seeds"][0], first_repeat / method, args.smoke_test)))
        return
    if args.resume:
        saved = load_json(batch_dir / "manifest.json")
        for key in ("format_version", "methods", "protocol", "repeats", "base_seed", "seed_step", "seeds",
                    "smoke_test", "python", "source_hashes"):
            if saved.get(key) != manifest[key]:
                raise ValueError(f"Cannot resume: manifest differs on {key}")
    else:
        batch_dir.mkdir(parents=True, exist_ok=False)
        save_json(batch_dir / "manifest.json", manifest)

    rows = []
    completed_now = 0
    for index, seed in enumerate(manifest["seeds"]):
        repeat_dir = batch_dir / f"repeat_{index:02d}_seed_{seed}"
        if all((repeat_dir / method / "report.json").exists() for method in METHODS):
            rows.append(repeat_result(index, seed, repeat_dir))
            continue
        if args.max_repeats is not None and completed_now >= args.max_repeats:
            break
        # Rotate order so each method sees each position across repeats.
        offset = index % len(METHODS)
        order = METHODS[offset:] + METHODS[:offset]
        for method in order:
            run_search(method, seed, repeat_dir / method, args.smoke_test)
        rows.append(repeat_result(index, seed, repeat_dir))
        completed_now += 1
        write_summary(batch_dir, rows)
    if completed_now == 0:
        write_summary(batch_dir, rows)


if __name__ == "__main__":
    main()
