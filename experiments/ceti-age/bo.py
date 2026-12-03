"""Fixed-topology Bayesian optimization on CeTI-Age, excluding e and r by default.

Run from the repository root with ``python experiments/ceti-age/bo.py``.
Full runs evaluate the selected model on held-out test subjects after search.
Use ``--no-evaluate-test`` to skip that final evaluation.
"""

import os

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import sys
from time import perf_counter
import warnings

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ceti-age"))

import numpy as np
import reservoirpy as rpy
from ceti.models import construct_sequence_model, fit_sequences
from data import (DEFAULT_DATA_ROOT, DEFAULT_SPLIT_PATH, DIFFICULT_TASKS, FEATURE_SETS, TASK_SETS,
                  as_esnas_arrays, load_test, prepare_data)
from metrics import SegmentMetric, evaluate_selected, predict_scores
from src.algorithms.ESN_BO import ESN_BO
from src.algorithms.types import EvalParams, ExperimentData
from src.parallel_processing import executeParallelBatch


SPLIT_SEED = 1234123123
DEFAULT_BOUNDS = {
    "1_units": (32, 512),
    "1_lr": (0.2, 1.0),
    "1_sr": (0.2, 1.5),
    "1_input_connectivity": (0.05, 0.5),
    "1_rc_connectivity": (0.05, 0.5),
    "2_ridge": (0.0, 1e-3),
}


def evaluate_initialization(architecture, data, metrics, frames, warmup, seed, keep_model):
    """Worker entry point; a failed seed cannot contribute a favorable score."""
    started = perf_counter()
    try:
        rpy.verbosity(0)
        rpy.set_seed(seed)
        np.random.seed(seed)
        model = construct_sequence_model(architecture)
        train_x = list(data.trainX.reshape(-1, frames, data.trainX.shape[-1]))
        classes = data.trainY.shape[-1]
        train_y = list(data.trainY.reshape(-1, frames, classes))
        val_x = data.valX.reshape(-1, frames, data.valX.shape[-1])
        fit_sequences(model, train_x, train_y, warmup=warmup, ridge_passes=1)
        scores = predict_scores(model, val_x, classes)
        errors = [metric(data.valY, scores) for metric in metrics]
        if not np.isfinite(errors).all():
            raise ValueError("Non-finite validation metric")
        return {"status": "ok", "seed": seed, "errors": errors,
                "seconds": perf_counter() - started,
                "model": model if keep_model else None}
    except Exception as exc:
        return {"status": "invalid", "seed": seed,
                "error": f"{type(exc).__name__}: {exc}",
                "seconds": perf_counter() - started, "model": None}


class CetiAgeBO(ESN_BO):
    """Use the repo's fixed-topology BO with segment-aware, multi-seed fitness."""

    def __init__(self, *args, frames=20, warmup=3, initialization_seed=SPLIT_SEED,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.frames = frames
        self.warmup = warmup
        self.initialization_seed = initialization_seed
        self.candidate_details = []
        self.best_architecture = None
        self.best_errors = None
        self.search_started = None

    def evaluate(self, individual):
        started = perf_counter()
        seeds = [self.initialization_seed + 1000 * index
                 for index in range(self.evalParams.numEvals)]
        jobs = [
            (individual, self.experimentData, self.evalParams.errorMetrics,
             self.frames, self.warmup, seed, index == 0)
            for index, seed in enumerate(seeds)
        ]
        results = executeParallelBatch(
            evaluate_initialization, jobs, min(self.n_jobs, len(jobs)),
            self.evalParams.timeout, log_level=1)
        successful = [result for result in results
                      if result is not None and result["status"] == "ok"]
        complete = len(successful) == len(jobs)
        if complete:
            errors = np.mean([result["errors"] for result in successful], axis=0).tolist()
            first_model = results[0]["model"]
        else:
            errors = list(self.evalParams.defaultErrors)
            first_model = None

        details = {
            "seeds": seeds, "successful_initializations": len(successful),
            "timed_out_initializations": sum(result is None for result in results),
            "invalid_initializations": [result["error"] for result in results
                                        if result is not None and result["status"] == "invalid"],
            "success": complete,
            "initialization_seconds": [None if result is None else result["seconds"]
                                       for result in results],
        }
        elapsed = perf_counter() - started
        self.paramsTested.append(individual)
        self.performances.append(errors)
        self.times.append(elapsed)
        self.candidate_details.append(details)
        if first_model is not None and (self.best_errors is None or errors[0] < self.best_errors[0]):
            self.bestModel = first_model
            self.best_architecture = individual
            self.best_errors = errors
        details["scheduled_fit_slots_so_far"] = len(self.paramsTested) * self.evalParams.numEvals
        details["elapsed_search_seconds"] = (
            perf_counter() - self.search_started if self.search_started is not None else None)
        details["best_mean_validation_macro_f1_so_far"] = (
            1.0 - self.best_errors[0] if self.best_errors is not None else None)
        print(f"Candidate {len(self.paramsTested)}: mean validation F1={1-errors[0]:.4f}; "
              f"valid seeds={len(successful)}/{len(jobs)}; {elapsed:.1f}s", flush=True)
        return errors


def prepare_inputs(data_root, split_manifest, frames, task_set="reaching4",
                   feature_set="all", exclude_tasks=()):
    arrays, metadata = prepare_data(data_root=data_root, split_path=split_manifest,
                                    frames=frames, feature_set=feature_set,
                                    seed=SPLIT_SEED, scale=True, task_set=task_set,
                                    exclude_tasks=exclude_tasks)
    classes = len(metadata["class_names"])
    train_flat, train_y = as_esnas_arrays(arrays["train_x"], arrays["train_y"], classes)
    val_flat, val_y = as_esnas_arrays(arrays["val_x"], arrays["val_y"], classes)
    data = ExperimentData(train_flat, train_y, val_flat, val_y, None, None)
    return data, arrays["val_y"], metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--split-manifest", type=Path, default=DEFAULT_SPLIT_PATH)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--seed", type=int, default=SPLIT_SEED,
                        help="BO and first reservoir-initialization seed; does not change subject split.")
    parser.add_argument("--frames", type=int, default=20)
    parser.add_argument("--task-set", choices=tuple(TASK_SETS), default="all30",
                        help="reaching4 uses prepared repetitions; all30 uses one raw recording per example.")
    parser.add_argument("--feature-set", choices=FEATURE_SETS,
                        help="Default is temporal bins for all30, raw channels for reaching4.")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--random-points", type=int, default=9,
                        help="Random BO proposals after one seed-model probe.")
    parser.add_argument("--iterations", type=int, default=290,
                        help="Bayesian proposals; defaults give 300 candidates / 900 fit slots.")
    parser.add_argument("--num-evals", type=int, default=3)
    parser.add_argument("--n-jobs", type=int, default=3,
                        help="Parallel reservoir initializations per BO candidate.")
    parser.add_argument("--timeout", type=float, default=60,
                        help="Seconds per parallel batch of initializations.")
    parser.add_argument("--min-units", type=int, default=32)
    parser.add_argument("--max-units", type=int, default=512)
    parser.add_argument("--evaluate-test", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="Load held-out test subjects once after BO selection (default for full runs).")
    parser.add_argument("--smoke-test", action="store_true",
                        help="Three candidates, one initialization; no test evaluation.")
    args = parser.parse_args()
    if args.feature_set is None:
        args.feature_set = "temporal_bins" if args.task_set == "all30" else "all"
    if args.smoke_test and args.evaluate_test is True:
        parser.error("Smoke tests cannot evaluate held-out test subjects.")
    if args.evaluate_test is None:
        args.evaluate_test = not args.smoke_test
    if args.task_set == "all30" and args.feature_set == "hand3":
        parser.error("hand3 is available only with --task-set reaching4.")
    if args.task_set == "reaching4" and args.feature_set == "temporal_bins":
        parser.error("Use another feature set with --task-set reaching4.")
    excluded_tasks = DIFFICULT_TASKS if args.task_set == "all30" else ()
    if args.smoke_test:
        args.random_points, args.iterations = 1, 1
        args.num_evals, args.n_jobs = 1, 1
    if (args.frames < 2 or not 0 <= args.warmup < args.frames or
            args.random_points < 0 or args.iterations < 0 or
            args.num_evals < 1 or args.n_jobs < 1 or args.timeout <= 0 or
            args.min_units < 1 or args.max_units <= args.min_units):
        parser.error("Invalid frames, washout, search budget, worker count, timeout, or unit bounds.")
    run_started = perf_counter()
    rpy.verbosity(0)
    output = args.output_dir or (ROOT / "results" / "ceti_age_bo" /
                                 datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    output.mkdir(parents=True, exist_ok=False)
    config = {key: str(value) if isinstance(value, Path) else value
              for key, value in vars(args).items()}
    bounds = dict(DEFAULT_BOUNDS, **{"1_units": (args.min_units, args.max_units)})
    seed_units = min(max(328, args.min_units), args.max_units)
    config.update(topology="Input -> Reservoir -> Ridge",
                  excluded_tasks=excluded_tasks,
                  split_seed=SPLIT_SEED, bounds=bounds,
                  seed_model={"units": seed_units, "lr": 0.65, "sr": 0.4,
                              "input_connectivity": 0.05, "rc_connectivity": 0.5,
                              "ridge": 1e-5},
                  candidate_count=1 + args.random_points + args.iterations,
                  scheduled_fit_slots=(1 + args.random_points + args.iterations) * args.num_evals,
                  selection="Mean segment-level validation macro-F1 across all fixed seeds; every seed must succeed.")
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    load_started = perf_counter()
    data, val_labels, metadata = prepare_inputs(
        args.data_root, args.split_manifest, args.frames, args.task_set,
        args.feature_set, excluded_tasks)
    data_load_seconds = perf_counter() - load_started
    classes = len(metadata["class_names"])
    config["class_names"] = metadata["class_names"]
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    data_summary = {
        "task_set": args.task_set, "feature_set": args.feature_set,
        "excluded_tasks": metadata["excluded_tasks"],
        "class_names": metadata["class_names"],
        "train_segments": len(metadata["train_records"]),
        "validation_segments": len(metadata["validation_records"]),
        "held_out_test_segments_in_inventory": len(metadata["test_records"]),
        "train_class_counts": dict(Counter(record["task"] for record in metadata["train_records"])),
        "validation_class_counts": dict(Counter(record["task"] for record in metadata["validation_records"])),
        "train_subjects": metadata["split"]["train"],
        "validation_subjects": metadata["split"]["validation"],
        "test_subjects": metadata["split"]["test"],
        "feature_scale": metadata["scale"], "input_columns": metadata["columns"],
        "test_contents_loaded": False,
    }
    (output / "data.json").write_text(json.dumps(data_summary, indent=2) + "\n", encoding="utf-8")
    print(f"BO: train {data.trainX.shape}, validation {data.valX.shape}; "
          f"{args.frames} frames/segment; {classes} tasks; feature_set={args.feature_set}; "
          f"candidates={config['candidate_count']}; "
          f"fit slots={config['scheduled_fit_slots']}", flush=True)

    architecture = {
        "nodes": [
            {"type": "Input", "params": {"input_dim": data.trainX.shape[-1]}},
            {"type": "Reservoir", "params": {
                name: value for name, value in config["seed_model"].items()
                if name != "ridge"
            }},
            {"type": "Ridge", "params": {"output_dim": classes, "ridge": config["seed_model"]["ridge"]}},
        ],
        "edges": [[0, 1], [1, 2]],
    }
    eval_params = EvalParams(
        numEvals=args.num_evals,
        errorMetrics=[SegmentMetric(args.frames, args.warmup, "f1_error", classes),
                      SegmentMetric(args.frames, args.warmup, "accuracy", classes)],
        defaultErrors=[1.0, 0.0], timeout=args.timeout, memoryLimit=0,
        minimizeFitness=True, isAutoRegressive=False,
    )
    bo = CetiAgeBO(
        data, eval_params, n_rand=args.random_points, iterations=args.iterations,
        seedModel=architecture, n_jobs=args.n_jobs,
        saveLocation=str(output / "backup.obj"),
        random_state=args.seed, probe_seed=True, verbose=0,
        frames=args.frames, warmup=args.warmup, initialization_seed=args.seed,
    )
    bo.pbounds.update(bounds)
    started = perf_counter()
    bo.search_started = started
    bo.run()
    search_seconds = perf_counter() - started
    if bo.bestModel is None:
        raise RuntimeError(f"BO found no valid model. Check {output} and per-candidate logs.")

    val_x = data.valX.reshape(-1, args.frames, data.valX.shape[-1])
    validation = evaluate_selected(bo.bestModel, val_x, val_labels,
                                   metadata["validation_records"], args.warmup, classes)
    test = None
    if args.evaluate_test:
        test_x, test_y = load_test(args.data_root, metadata)
        test = evaluate_selected(bo.bestModel, test_x, test_y,
                                 metadata["test_records"], args.warmup, classes)
        data_summary["test_contents_loaded"] = True
        (output / "data.json").write_text(json.dumps(data_summary, indent=2) + "\n", encoding="utf-8")

    trace = [
        {"index": index, "architecture": architecture, "errors": errors,
         "seconds": seconds, **details}
        for index, (architecture, errors, seconds, details) in enumerate(zip(
            bo.paramsTested, bo.performances, bo.times, bo.candidate_details))
    ]
    report = {
        "data_load_seconds": data_load_seconds,
        "search_seconds": search_seconds,
        "total_seconds": perf_counter() - run_started,
        "candidates_evaluated": len(trace),
        "scheduled_fit_slots": len(trace) * args.num_evals,
        "successful_candidates": sum(item["success"] for item in trace),
        "timed_out_initializations": sum(item["timed_out_initializations"] for item in trace),
        "invalid_initializations": sum(len(item["invalid_initializations"]) for item in trace),
        "selection_mean_validation_macro_f1": 1.0 - bo.best_errors[0],
        "selection_mean_validation_accuracy": bo.best_errors[1],
        "selected_architecture": bo.best_architecture,
        "selected_model_seed": args.seed,
        "selected_model_validation": validation,
        "held_out_test": test,
        "trace": trace,
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Selection mean validation F1={1.0-bo.best_errors[0]:.4f}; "
          f"first-seed validation F1={validation['pooled']['macro_f1']:.4f}", flush=True)
    if test is not None:
        print(f"Held-out test F1={test['pooled']['macro_f1']:.4f}", flush=True)
    print(f"Timing: data load={data_load_seconds:.1f}s; search={search_seconds:.1f}s; "
          f"total={report['total_seconds']:.1f}s", flush=True)
    print(f"Results: {output}", flush=True)


if __name__ == "__main__":
    main()
