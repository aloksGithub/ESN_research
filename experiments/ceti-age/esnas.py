"""ESNAS search on CeTI-Age tasks, excluding e and r by default.

Run from the repository root with ``python experiments/ceti-age/esnas.py``.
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
import random
import sys
from time import perf_counter
import warnings

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ceti-age"))

import numpy as np
import reservoirpy as rpy

rpy.verbosity(0)

from data import (DEFAULT_DATA_ROOT, DEFAULT_SPLIT_PATH, DIFFICULT_TASKS, FEATURE_SETS, TASK_SETS,
                  as_experiment_data, load_test, prepare_data)
from metrics import SegmentMetric, evaluate_selected
from search import CetiAgeESNAS
from src.algorithms.types import EvalParams, GAParams, ModelParams


SPLIT_SEED = 1234123123


def seed_architecture(input_dim, output_dim, units=328):
    return {
        "nodes": [
            {"type": "Input", "params": {"input_dim": input_dim}},
            {"type": "Reservoir", "params": {
                "units": units, "lr": 0.65, "sr": 0.5,
                "input_connectivity": 0.05, "rc_connectivity": 0.5,
            }},
            {"type": "Ridge", "params": {"output_dim": output_dim, "ridge": 1e-5}},
        ],
        "edges": [[0, 1], [1, 2]],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--split-manifest", type=Path, default=DEFAULT_SPLIT_PATH)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--seed", type=int, default=SPLIT_SEED,
                        help="Search and first reservoir seed; does not change the subject split.")
    parser.add_argument("--frames", type=int, default=20)
    parser.add_argument("--task-set", choices=tuple(TASK_SETS), default="all30",
                        help="reaching4 uses prepared repetitions; all30 uses one raw recording per example.")
    parser.add_argument("--feature-set", choices=FEATURE_SETS,
                        help="Default is temporal bins for all30, raw channels for reaching4.")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--population", type=int, default=20)
    parser.add_argument("--no-stagnation-reset", action="store_true",
                        help="Keep the scheduled candidate count fixed during stagnation.")
    parser.add_argument("--generations", type=int, default=10,
                        help="GA generations after the initial population.")
    parser.add_argument("--bo-init", type=int, default=0)
    parser.add_argument("--bo-iter", type=int, default=4,
                        help="BO proposals per architecture after its seed probe.")
    parser.add_argument("--num-evals", type=int, default=3,
                        help="Fixed reservoir initializations per BO proposal.")
    parser.add_argument("--n-jobs", type=int, default=20,
                        help="Concurrent architecture workers within each population.")
    parser.add_argument("--timeout", type=float, default=60,
                        help="Seconds per initialization; architecture worker budget scales with BO probes and seeds.")
    parser.add_argument("--memory-limit", type=float,
                        help="Estimated MB per architecture; default 128 for reaching4 or 320 for all30. Not a pool cap.")
    parser.add_argument("--min-nodes", type=int, default=1,
                        help="Minimum intermediate nodes, excluding input and final readout.")
    parser.add_argument("--max-nodes", type=int, default=2,
                        help="Maximum intermediate nodes, excluding input and final readout.")
    parser.add_argument("--evaluate-test", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="Evaluate the selected model once on held-out test subjects (default for full runs).")
    parser.add_argument("--smoke-test", action="store_true",
                        help="Eight small fits across two workers; no held-out test.")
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
    if args.memory_limit is None:
        args.memory_limit = 128 if args.task_set == "reaching4" else 320
    if args.smoke_test:
        args.population, args.generations = 4, 1
        args.bo_init, args.bo_iter = 0, 0
        args.num_evals, args.n_jobs = 1, 2
        args.min_nodes, args.max_nodes = 1, 1
    if (args.frames < 2 or not 0 <= args.warmup < args.frames or
            args.population < 4 or args.generations < 0 or
            args.bo_init < 0 or args.bo_iter < 0 or
            args.num_evals < 1 or args.n_jobs < 1 or args.timeout <= 0 or
            args.memory_limit <= 0 or args.min_nodes < 1 or
            args.max_nodes < args.min_nodes):
        parser.error("Invalid frame, worker, GA, BO, timeout, or architecture bounds.")
    run_started = perf_counter()
    rpy.verbosity(0)
    output = args.output_dir or (ROOT / "results" / "esnas_ceti_age" /
                                 datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    output.mkdir(parents=True, exist_ok=False)
    config = {key: str(value) if isinstance(value, Path) else value
              for key, value in vars(args).items()}
    bo_evaluations = 1 + args.bo_init + args.bo_iter
    nominal_architectures = args.population * (args.generations + 1)
    config.update(split_seed=SPLIT_SEED,
                  excluded_tasks=excluded_tasks,
                  topology="ESNAS GA + Bayesian parameter search",
                  bo_evaluations_per_architecture=bo_evaluations,
                  nominal_architectures=nominal_architectures,
                  nominal_fit_slots=nominal_architectures * bo_evaluations * args.num_evals,
                  selection="Mean segment-level validation macro-F1 across all fixed seeds; every seed must succeed.",
                  selected_model="First predetermined initialization of the winning architecture.")
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    load_started = perf_counter()
    arrays, metadata = prepare_data(data_root=args.data_root, split_path=args.split_manifest,
                                    frames=args.frames, feature_set=args.feature_set,
                                    seed=SPLIT_SEED, scale=True, task_set=args.task_set,
                                    exclude_tasks=excluded_tasks)
    data_load_seconds = perf_counter() - load_started
    classes = len(metadata["class_names"])
    data = as_experiment_data(arrays, classes)
    config["class_names"] = metadata["class_names"]
    data_summary = {
        "task_set": args.task_set, "feature_set": args.feature_set,
        "excluded_tasks": metadata["excluded_tasks"],
        "class_names": metadata["class_names"],
        "train_shape": metadata["train_shape"],
        "validation_shape": metadata["validation_shape"],
        "held_out_test_segments_in_inventory": len(metadata["test_records"]),
        "train_class_counts": dict(Counter(record["task"] for record in metadata["train_records"])),
        "validation_class_counts": dict(Counter(record["task"] for record in metadata["validation_records"])),
        "train_subjects": metadata["split"]["train"],
        "validation_subjects": metadata["split"]["validation"],
        "test_subjects": metadata["split"]["test"],
        "input_columns": metadata["columns"],
        "feature_scale": metadata["scale"],
        "test_contents_loaded": False,
    }
    (output / "data.json").write_text(json.dumps(data_summary, indent=2) + "\n", encoding="utf-8")
    print(f"ESNAS: train {data.trainX.shape}, validation {data.valX.shape}; "
          f"{args.frames} frames/segment; {classes} tasks; feature_set={args.feature_set}; "
          f"n_jobs={args.n_jobs}; "
          f"nominal fit slots={config['nominal_fit_slots']}", flush=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    rpy.set_seed(args.seed)
    evaluation = EvalParams(
        numEvals=args.num_evals,
        errorMetrics=[SegmentMetric(args.frames, args.warmup, "f1_error", classes),
                      SegmentMetric(args.frames, args.warmup, "accuracy", classes)],
        defaultErrors=[1.0, 0.0], timeout=args.timeout,
        memoryLimit=args.memory_limit, minimizeFitness=True,
        isAutoRegressive=False,
    )
    ga_params = GAParams(
        generations=args.generations, populationSize=args.population,
        crossoverProbability=0.0 if args.smoke_test else 0.7,
        mutationProbability=0.0 if args.smoke_test else 0.2,
        eliteSize=1, stagnationReset=args.generations + 1 if args.no_stagnation_reset else 5,
    )
    input_dim = data.trainX.shape[-1]
    seeds = ([seed_architecture(input_dim, classes, units) for units in (16, 32, 64, 128)]
             if args.smoke_test else [seed_architecture(input_dim, classes)])
    config["seed_architectures"] = seeds
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    ga = CetiAgeESNAS(
        data, evaluation, ga_params, ModelParams((args.min_nodes, args.max_nodes)),
        seedModels=seeds, n_jobs=args.n_jobs,
        saveLocation=str(output / "backup.obj"),
        bo_init=args.bo_init, bo_iter=args.bo_iter,
        frames=args.frames, warmup=args.warmup,
        ridge_passes=1, seed=args.seed,
    )
    started = perf_counter()
    ga.search_started = started
    ga = ga.run()
    search_seconds = perf_counter() - started
    if ga.bestModel is None:
        raise RuntimeError(f"ESNAS found no valid model. Check {output} for checkpoints.")

    best_index = min(range(len(ga.fitnesses)), key=lambda index: ga.fitnesses[index][0])
    val_x = arrays["val_x"]
    validation = evaluate_selected(ga.bestModel, val_x, arrays["val_y"],
                                   metadata["validation_records"], args.warmup, classes)
    test = None
    if args.evaluate_test:
        test_x, test_y = load_test(args.data_root, metadata)
        test = evaluate_selected(ga.bestModel, test_x, test_y,
                                 metadata["test_records"], args.warmup, classes)
        data_summary["test_contents_loaded"] = True
        (output / "data.json").write_text(json.dumps(data_summary, indent=2) + "\n", encoding="utf-8")
    report = {
        "data_load_seconds": data_load_seconds,
        "search_seconds": search_seconds,
        "total_seconds": perf_counter() - run_started,
        "evaluated_proposals": len(ga.fitnesses),
        "scheduled_fit_slots": len(ga.fitnesses) * args.num_evals,
        "penalized_proposals": sum(fitness[0] == evaluation.defaultErrors[0]
                                   for fitness in ga.fitnesses),
        "selection_mean_validation_macro_f1": 1.0 - ga.bestFitness[0],
        "selection_mean_validation_accuracy": ga.bestFitness[1],
        "selected_architecture": ga.architectures[best_index],
        "selected_model_seed": args.seed,
        "selected_model_validation": validation,
        "held_out_test": test,
        "generation_times": ga.generationTimes,
        "search_progress": ga.search_progress,
        "model_generation_indices": ga.modelGenerationIndices,
        "trace": [
            {"index": index, "architecture": architecture,
             "validation_f1_error": fitness[0],
             "validation_accuracy": fitness[1],
             "penalized": fitness[0] == evaluation.defaultErrors[0]}
            for index, (architecture, fitness) in enumerate(zip(ga.architectures, ga.fitnesses))
        ],
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Selection mean validation F1={1.0-ga.bestFitness[0]:.4f}; "
          f"first-seed validation F1={validation['pooled']['macro_f1']:.4f}", flush=True)
    if test is not None:
        print(f"Held-out test F1={test['pooled']['macro_f1']:.4f}", flush=True)
    print(f"Timing: data load={data_load_seconds:.1f}s; search={search_seconds:.1f}s; "
          f"total={report['total_seconds']:.1f}s", flush=True)
    print(f"Results: {output}", flush=True)


if __name__ == "__main__":
    main()
