"""Compare CeTI-Age ESNAS and BO reports by search wall time."""

import argparse
import json
from pathlib import Path


MATCH_FIELDS = ("task_set", "feature_set", "class_names", "excluded_tasks",
                "train_subjects", "validation_subjects", "test_subjects")


def read_run(path):
    directory = Path(path)
    if directory.is_file():
        directory = directory.parent
    report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    data = json.loads((directory / "data.json").read_text(encoding="utf-8"))
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    return directory, report, data, config


def progress_points(method, report):
    rows = report["search_progress"] if method in ("ESNAS", "GA") else report["trace"]
    points = [(row["elapsed_search_seconds"],
               row["best_mean_validation_macro_f1_so_far"],
               row["scheduled_fit_slots_so_far"])
              for row in rows]
    if not points or any(point[0] is None or point[1] is None for point in points):
        raise ValueError(f"{method} report has no usable search-time progress")
    if any(left[0] > right[0] for left, right in zip(points, points[1:])):
        raise ValueError(f"{method} progress times are not increasing")
    return points


def at_time(points, seconds):
    completed = [point for point in points if point[0] <= seconds]
    return completed[-1] if completed else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("esnas_run", type=Path, help="ESNAS result directory or report.json")
    parser.add_argument("bo_run", type=Path, help="BO result directory or report.json")
    args = parser.parse_args()
    runs = {"ESNAS": read_run(args.esnas_run), "BO": read_run(args.bo_run)}
    esnas_data, bo_data = runs["ESNAS"][2], runs["BO"][2]
    mismatched = [field for field in MATCH_FIELDS if esnas_data.get(field) != bo_data.get(field)]
    if runs["ESNAS"][3].get("frames") != runs["BO"][3].get("frames"):
        mismatched.append("frames")
    if mismatched:
        parser.error("Runs use different data protocols: " + ", ".join(mismatched))

    progress = {name: progress_points(name, row[1]) for name, row in runs.items()}
    common_seconds = min(row[1]["search_seconds"] for row in runs.values())
    print(f"Matched protocol: {esnas_data['feature_set']}, "
          f"{runs['ESNAS'][3]['frames']} frames, {len(esnas_data['class_names'])} classes")
    print("| Method | Search min | Total min | Fit slots | Selection val F1 | Test F1 |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    for name, (_, report, _, _) in runs.items():
        test = report.get("held_out_test")
        test_f1 = f"{test['pooled']['macro_f1']:.4f}" if test else "--"
        print(f"| {name} | {report['search_seconds'] / 60:.1f} | "
              f"{report['total_seconds'] / 60:.1f} | "
              f"{report['scheduled_fit_slots']} | "
              f"{report['selection_mean_validation_macro_f1']:.4f} | {test_f1} |")
    print(f"\nBest validation F1 by the shared {common_seconds / 60:.1f}-minute "
          "search-time mark:")
    for name, points in progress.items():
        point = at_time(points, common_seconds)
        if point is None:
            print(f"  {name}: no completed progress checkpoint yet")
        else:
            print(f"  {name}: {point[1]:.4f} after {point[0] / 60:.1f} min "
                  f"({point[2]} scheduled fit slots)")
    print("ESNAS checkpoints occur after batches; BO checkpoints occur after candidates.")


if __name__ == "__main__":
    main()
