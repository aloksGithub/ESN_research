"""Run paired CeTI-Age temporal-bin searches with distinct search seeds.

Use --max-pairs 1 for the full-budget pilot, then --resume the same output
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
PROTOCOL = {"task_set": "all30", "feature_set": "temporal_bins", "frames": 20,
            "esnas_nominal_fit_slots": 1800, "bo_scheduled_fit_slots": 900}
PINNED_FILES = ("ceti-age/data.py", "ceti-age/search.py", "ceti-age/metrics.py",
                "ceti/models.py", "experiments/ceti-age/esnas.py",
                "experiments/ceti-age/bo.py", "experiments/ceti-age/compare_runs.py",
                "experiments/ceti-age/repeat_runs.py", "src/algorithms/ESN_GA_BO.py",
                "src/parallel_processing.py")
FIELDS = ("repeat", "seed", "esnas_test_f1", "bo_test_f1", "test_f1_difference",
          "esnas_selection_validation_f1", "bo_selection_validation_f1",
          "esnas_search_seconds", "bo_search_seconds", "esnas_fit_slots",
          "bo_fit_slots", "shared_search_seconds", "esnas_validation_at_shared_time",
          "bo_validation_at_shared_time", "esnas_penalized_proposals",
          "bo_timed_out_initializations")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def search_command(method, seed, directory, smoke_test):
    script = EXPERIMENT_DIR / f"{method}.py"
    command = [sys.executable, str(script), "--task-set", "all30",
               "--feature-set", "temporal_bins", "--frames", "20",
               "--warmup", "3", "--seed", str(seed),
               "--output-dir", str(directory)]
    if method == "esnas":
        command += ["--population", "20", "--generations", "5", "--bo-init", "0",
                    "--bo-iter", "4", "--num-evals", "3", "--n-jobs", "20",
                    "--timeout", "60", "--memory-limit", "320",
                    "--min-nodes", "1", "--max-nodes", "2"]
    else:
        command += ["--random-points", "9", "--iterations", "290",
                    "--num-evals", "3", "--n-jobs", "3", "--timeout", "60",
                    "--min-units", "32", "--max-units", "512"]
    command += ["--smoke-test", "--no-evaluate-test"] if smoke_test else ["--evaluate-test"]
    return command


def run_search(method, seed, directory, smoke_test):
    command = search_command(method, seed, directory, smoke_test)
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


def pair_result(index, seed, pair_dir):
    reports = {method: load_json(pair_dir / method / "report.json")
               for method in ("esnas", "bo")}
    configs = {method: load_json(pair_dir / method / "config.json")
               for method in reports}
    data = {method: load_json(pair_dir / method / "data.json")
            for method in reports}
    for method in reports:
        config, summary = configs[method], data[method]
        if (config["seed"] != seed or config["frames"] != 20 or
                summary["feature_set"] != "temporal_bins" or
                len(summary["class_names"]) != 17):
            raise ValueError(f"Unexpected {method} configuration in {pair_dir}")
    for field in ("class_names", "excluded_tasks", "train_subjects",
                  "validation_subjects", "test_subjects"):
        if data["esnas"][field] != data["bo"][field]:
            raise ValueError(f"ESNAS and BO differ on {field} in {pair_dir}")
    esnas, bo = reports["esnas"], reports["bo"]
    shared = min(esnas["search_seconds"], bo["search_seconds"])
    esnas_point = at_time(progress_points("ESNAS", esnas), shared)
    bo_point = at_time(progress_points("BO", bo), shared)
    esnas_test = esnas["held_out_test"]
    bo_test = bo["held_out_test"]
    esnas_f1 = esnas_test["pooled"]["macro_f1"] if esnas_test else None
    bo_f1 = bo_test["pooled"]["macro_f1"] if bo_test else None
    return {
        "repeat": index, "seed": seed,
        "esnas_test_f1": esnas_f1, "bo_test_f1": bo_f1,
        "test_f1_difference": esnas_f1 - bo_f1 if esnas_f1 is not None and bo_f1 is not None else None,
        "esnas_selection_validation_f1": esnas["selection_mean_validation_macro_f1"],
        "bo_selection_validation_f1": bo["selection_mean_validation_macro_f1"],
        "esnas_search_seconds": esnas["search_seconds"],
        "bo_search_seconds": bo["search_seconds"],
        "esnas_fit_slots": esnas["scheduled_fit_slots"],
        "bo_fit_slots": bo["scheduled_fit_slots"],
        "shared_search_seconds": shared,
        "esnas_validation_at_shared_time": esnas_point[1] if esnas_point else None,
        "bo_validation_at_shared_time": bo_point[1] if bo_point else None,
        "esnas_penalized_proposals": esnas["penalized_proposals"],
        "bo_timed_out_initializations": bo["timed_out_initializations"],
    }


def write_summary(batch_dir, rows):
    save_json(batch_dir / "summary.json", {"completed_pairs": len(rows), "runs": rows})
    with (batch_dir / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    if not rows:
        return
    print(f"Completed {len(rows)} pairs; summary: {batch_dir / 'summary.csv'}", flush=True)
    for key in ("esnas_test_f1", "bo_test_f1", "test_f1_difference"):
        values = [row[key] for row in rows if row[key] is not None]
        if values:
            spread = statistics.stdev(values) if len(values) > 1 else 0.0
            print(f"  {key}: mean={statistics.mean(values):.4f}, SD={spread:.4f}", flush=True)
    for method in ("esnas", "bo"):
        print(f"  {method} mean search time: "
              f"{statistics.mean(row[f'{method}_search_seconds'] for row in rows) / 60:.1f} min",
              flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=10,
                        help="Planned number of paired runs (default: 10).")
    parser.add_argument("--base-seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--seed-step", type=int, default=10000,
                        help="Keep at least 3000 apart to avoid overlap among three fit seeds.")
    parser.add_argument("--output-dir", type=Path,
                        help="Batch directory; use the same path with --resume.")
    parser.add_argument("--max-pairs", type=int,
                        help="Run at most this many pairs now; use 1 for the full-budget pilot.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke-test", action="store_true",
                        help="Use both scripts' bounded smoke modes without test evaluation.")
    args = parser.parse_args()
    if args.repeats < 1 or args.seed_step < 3000 or (args.max_pairs is not None and args.max_pairs < 1):
        parser.error("Require repeats >= 1, seed-step >= 3000, and max-pairs >= 1.")
    if args.resume and args.output_dir is None:
        parser.error("--resume requires --output-dir.")
    batch_dir = args.output_dir or (ROOT / "results" / "ceti_age_repeats" /
                                    datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    batch_dir = batch_dir.resolve()
    manifest = {"protocol": PROTOCOL, "repeats": args.repeats,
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
        first_pair = batch_dir / f"repeat_00_seed_{manifest['seeds'][0]}"
        for method in ("esnas", "bo"):
            print("Example command:", subprocess.list2cmdline(search_command(
                method, manifest["seeds"][0], first_pair / method, args.smoke_test)))
        return
    if args.resume:
        saved = load_json(batch_dir / "manifest.json")
        for key in ("protocol", "repeats", "base_seed", "seed_step", "seeds",
                    "smoke_test", "python", "source_hashes"):
            if saved[key] != manifest[key]:
                raise ValueError(f"Cannot resume: manifest differs on {key}")
    else:
        batch_dir.mkdir(parents=True, exist_ok=False)
        save_json(batch_dir / "manifest.json", manifest)

    rows = []
    completed_now = 0
    for index, seed in enumerate(manifest["seeds"]):
        pair_dir = batch_dir / f"repeat_{index:02d}_seed_{seed}"
        if (pair_dir / "esnas" / "report.json").exists() and (pair_dir / "bo" / "report.json").exists():
            rows.append(pair_result(index, seed, pair_dir))
            continue
        if args.max_pairs is not None and completed_now >= args.max_pairs:
            break
        # Alternate order so the first method does not always receive the same
        # machine-load or thermal conditions.
        order = ("esnas", "bo") if index % 2 == 0 else ("bo", "esnas")
        for method in order:
            run_search(method, seed, pair_dir / method, args.smoke_test)
        rows.append(pair_result(index, seed, pair_dir))
        completed_now += 1
        write_summary(batch_dir, rows)
    if completed_now == 0:
        write_summary(batch_dir, rows)


if __name__ == "__main__":
    main()
