"""Subject-disjoint inputs for reaching segments or all raw task recordings.

The author's ``*_resampled.tsv`` files contain only RightHand XYZ. For the
full-body feature sets, this loader reuses the author's saved peak boundaries
to cut the corresponding raw 102-channel motion. Test motion is read only by
``load_test``, after model selection.
"""

import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


CLASS_NAMES = ("r01", "r02", "r03", "r07")
ALL_CLASS_NAMES = (
    "c01", *(f"e{index:02d}" for index in range(1, 6)),
    "g01", "g02", "h01", "h02",
    *(f"o{index:02d}" for index in range(1, 7)),
    *(f"r{index:02d}" for index in range(1, 9)),
    "s01", "u01", *(f"w{index:02d}" for index in range(1, 5)),
)
TASK_SETS = {"reaching4": CLASS_NAMES, "all30": ALL_CLASS_NAMES}
DIFFICULT_TASKS = (
    *(f"e{index:02d}" for index in range(1, 6)),
    *(f"r{index:02d}" for index in range(1, 9)),
)
FEATURE_SETS = (
    "all", "temporal_bins", "positions", "angles", "hand3", "hand_raw", "right_arm", "right_positions",
    "hand_relative_shoulder", "hand_relative_pelvis", "right_arm_from_start",
)
SOURCE_FRAMES = 100
DEFAULT_DATA_ROOT = (Path(__file__).resolve().parents[1] / "data" / "ceti_age_dataset" /
                     "ceti-age-kinematics" / "ceti-age-kinematics")
DEFAULT_SPLIT_PATH = Path(__file__).resolve().parent / "subject_split.json"


def _participants(root):
    path = root / "participants.tsv"
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    groups = {row["participant_id"]: row["participant_group"] for row in rows}
    if len(groups) != len(rows) or Counter(groups.values()) != {"OA": 20, "YA": 12}:
        raise ValueError(f"Unexpected participants or age groups in {path}")
    return groups


def inventory(data_root=DEFAULT_DATA_ROOT, task_set="reaching4"):
    """Inventory prepared reaching segments or every available raw task recording."""
    if task_set not in TASK_SETS:
        raise ValueError(f"task_set must be one of {tuple(TASK_SETS)}")
    root = Path(data_root)
    groups = _participants(root)
    if task_set == "all30":
        records = []
        for path in sorted(root.glob("sub-*/ses-*/motion/*_motion.tsv")):
            subject = path.parts[-4]
            task = path.name.split("_task-", 1)[1].split("_", 1)[0]
            if subject not in groups or task not in ALL_CLASS_NAMES:
                raise ValueError(f"Unexpected subject or task in {path}")
            records.append({"subject": subject, "age_group": groups[subject],
                            "task": task, "segment": 0,
                            "path": path.relative_to(root).as_posix()})
        if (not records or set(record["subject"] for record in records) != set(groups)
                or set(record["task"] for record in records) != set(ALL_CLASS_NAMES)):
            raise ValueError(f"Incomplete raw task recordings under {root}")
        return records, groups
    processed = root / "derivatives" / "processed"
    records = []
    for path in sorted(processed.glob("sub-*/ses-*/motion/*_motion_resampled.tsv")):
        subject = path.parts[-4]
        task = path.name.split("_task-", 1)[1].split("_", 1)[0]
        if subject not in groups or task not in CLASS_NAMES:
            raise ValueError(f"Unexpected subject or task in {path}")
        with path.open(encoding="utf-8-sig") as stream:
            header = stream.readline().rstrip("\r\n").split("\t")
            rows = sum(1 for line in stream if line.strip())
        if header != [f"RightHand_position_{axis}" for axis in "xyz"]:
            raise ValueError(f"Unexpected processed columns in {path}")
        if rows == 0 or rows % SOURCE_FRAMES:
            raise ValueError(f"Expected complete {SOURCE_FRAMES}-frame segments in {path}")
        relative_path = path.relative_to(root).as_posix()
        for index in range(rows // SOURCE_FRAMES):
            records.append({"subject": subject, "age_group": groups[subject],
                            "task": task, "segment": index, "path": relative_path})
    if not records or set(record["subject"] for record in records) != set(groups):
        raise ValueError(f"Incomplete processed reaching data under {processed}")
    return records, groups


def subject_split(groups, manifest_path=DEFAULT_SPLIT_PATH, seed=1234123123):
    """Read the fixed split or a precomputed subject-disjoint CV fold."""
    path = Path(manifest_path)
    if path.exists():
        split = json.loads(path.read_text(encoding="utf-8"))
        if split.get("seed") != seed:
            raise ValueError("Split seed differs from the saved manifest")
    else:
        rng = random.Random(seed)
        by_age = {age: sorted(subject for subject, group in groups.items()
                              if group == age) for age in ("OA", "YA")}
        for subjects in by_age.values():
            rng.shuffle(subjects)
        split = {
            "schema_version": 1, "seed": seed,
            "train": sorted(by_age["OA"][:12] + by_age["YA"][:8]),
            "validation": sorted(by_age["OA"][12:16] + by_age["YA"][8:10]),
            "test": sorted(by_age["OA"][16:] + by_age["YA"][10:]),
        }
    sets = [set(split[key]) for key in ("train", "validation", "test")]
    if (any(not group for group in sets) or
            any(sets[i] & sets[j] for i in range(3) for j in range(i)) or
            set.union(*sets) != set(groups)):
        raise ValueError("Saved split does not match the 32 dataset subjects")
    if split.get("schema_version") == 1:
        if [len(group) for group in sets] != [20, 6, 6]:
            raise ValueError("Saved fixed split must have 20/6/6 subjects")
        expected = ((12, 8), (4, 2), (4, 2))
    elif split.get("schema_version") == 2:
        if (split.get("outer_folds") != 5 or
                split.get("fold") not in range(5) or
                len(sets[1]) != 6 or len(sets[2]) not in (6, 7)):
            raise ValueError("Invalid five-fold CV split manifest")
        test_younger = len(sets[2]) - 4
        expected = ((12, 10 - test_younger), (4, 2), (4, test_younger))
    else:
        raise ValueError("Unknown split manifest schema_version")
    for subject_set, counts in zip(sets, expected):
        if tuple(sum(groups[subject] == age for subject in subject_set)
                 for age in ("OA", "YA")) != counts:
            raise ValueError("Saved split is not age-stratified")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8")
    return split


def _motion_paths(root, record):
    processed = root / record["path"]
    base = processed.name.removesuffix("_resampled.tsv")
    raw = root / record["subject"] / processed.parent.parent.name / "motion" / (base + ".tsv")
    peaks = processed.with_name(base + "_peaks.tsv")
    return processed, raw, peaks


def _boundaries(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    # The supplied pipeline pairs consecutive sorted events. In a few files
    # starts_reduced and targets_reduced are not in matching row order.
    events = [int(float(row["events_reduced"])) for row in rows
              if row["events_reduced"] not in ("", "n/a")]
    if not events or len(events) % 2 or any(a >= b for a, b in zip(events[::2], events[1::2])):
        raise ValueError(f"Invalid saved segment boundaries in {path}")
    return list(zip(events[::2], events[1::2]))


def _feature_columns(header, feature_set):
    motion = [column for column in header if column != "Timestamp"]
    if feature_set == "all":
        return motion
    if feature_set == "positions":
        return [column for column in motion if "_position_" in column]
    if feature_set == "angles":
        return [column for column in motion if "_position_" not in column]
    if feature_set == "hand_raw":
        return [f"RightHand_position_{axis}" for axis in "xyz"]
    if feature_set in ("right_arm", "right_positions", "right_arm_from_start"):
        right = [column for column in motion if column.startswith("Right")
                 and not any(part in column for part in
                             ("Leg", "Hip", "Foot", "Knee", "Ankle"))]
        if feature_set == "right_positions":
            return [column for column in right if "_position_" in column]
        return right
    if feature_set in ("hand_relative_shoulder", "hand_relative_pelvis"):
        reference = "RightShoulder" if feature_set == "hand_relative_shoulder" else "Pelvis"
        selected = [f"{joint}_position_{axis}"
                    for joint in ("RightHand", reference) for axis in "xyz"]
        if any(column not in motion for column in selected):
            raise ValueError(f"Missing hand or {reference} position columns")
        return selected
    raise ValueError(f"Unsupported raw feature set: {feature_set}")


def _transform_features(sample, source_columns, feature_set):
    """Derive sequence features before train-only scaling."""
    if feature_set in ("hand_relative_shoulder", "hand_relative_pelvis"):
        reference = "RightShoulder" if feature_set == "hand_relative_shoulder" else "Pelvis"
        hand = [source_columns.index(f"RightHand_position_{axis}") for axis in "xyz"]
        origin = [source_columns.index(f"{reference}_position_{axis}") for axis in "xyz"]
        return (sample[:, hand] - sample[:, origin],
                [f"RightHand_relative_{reference}_{axis}" for axis in "xyz"])
    if feature_set == "right_arm_from_start":
        return sample - sample[:1], [f"{column}_from_start" for column in source_columns]
    return sample, source_columns


def _resample(values, old_times, frames):
    if frames < 2 or len(values) < 2 or np.any(np.diff(old_times) <= 0):
        raise ValueError("Need at least two frames with increasing timestamps")
    new_times = np.linspace(old_times[0], old_times[-1], frames)
    return np.column_stack([np.interp(new_times, old_times, values[:, index])
                            for index in range(values.shape[1])])


def _resample_full_recording(path, frames, feature_set):
    """Read timestamps once, parsing full 102-channel rows only at interpolation points."""
    with path.open("rb") as stream:
        header = stream.readline().decode("utf-8-sig").rstrip("\r\n").split("\t")
        if not header or header[0] != "Timestamp":
            raise ValueError(f"Unexpected raw motion columns in {path}")
        selected = _feature_columns(header, feature_set)
        indices = [header.index(column) for column in selected]
        first_pos = stream.tell()
        first_line = stream.readline()
        stream.seek(0, 2)
        size = stream.tell()
        stream.seek(max(0, size - 4096))
        last_line = next((line for line in reversed(stream.read().splitlines())
                          if line.strip()), b"")
        if not first_line or not last_line:
            raise ValueError(f"Empty motion recording in {path}")
        start = float(first_line.split(b"\t", 1)[0])
        end = float(last_line.split(b"\t", 1)[0])
        if not np.isfinite([start, end]).all() or end <= start:
            raise ValueError(f"Invalid timestamps in {path}")
        targets = np.linspace(start, end, frames)
        samples = np.empty((frames, len(indices)), dtype=np.float64)
        stream.seek(first_pos)
        previous_time = None
        previous_line = None
        target_index = 0
        for line in stream:
            if not line.strip():
                continue
            current_time = float(line.split(b"\t", 1)[0])
            if previous_time is not None and current_time < previous_time:
                raise ValueError(f"Backward timestamps in {path}")
            if previous_time is not None and current_time == previous_time:
                # A few recordings repeat timestamps. Use the last row at that time.
                previous_line = line
                continue
            if target_index < frames and current_time > targets[target_index]:
                current_values = np.fromstring(line.decode("utf-8"), sep="\t")
                if len(current_values) != len(header):
                    raise ValueError(f"Unexpected raw motion row in {path}")
                if previous_line is not None:
                    previous_values = np.fromstring(previous_line.decode("utf-8"), sep="\t")
                while target_index < frames and current_time > targets[target_index]:
                    weight = (0.0 if previous_time is None else
                              (targets[target_index] - previous_time) /
                              (current_time - previous_time))
                    samples[target_index] = (
                        current_values[indices] if previous_time is None else
                        previous_values[indices] * (1.0 - weight) + current_values[indices] * weight
                    )
                    target_index += 1
            previous_time, previous_line = current_time, line
        if target_index == frames - 1 and previous_time == end:
            final_values = np.fromstring(previous_line.decode("utf-8"), sep="\t")
            if len(final_values) != len(header):
                raise ValueError(f"Unexpected final raw motion row in {path}")
            samples[-1] = final_values[indices]
            target_index += 1
        if target_index != frames or not np.isfinite(samples).all():
            raise ValueError(f"Could not resample all frames in {path}")
        return samples, selected


def _bin_full_recording(path, bins):
    """Summarize consecutive equal-count frame bins without dropping source rows."""
    with path.open(encoding="utf-8-sig") as stream:
        header = stream.readline().rstrip("\r\n").split("\t")
        if not header or header[0] != "Timestamp" or len(header) != 103:
            raise ValueError(f"Unexpected raw motion columns in {path}")
        values = np.loadtxt(stream, delimiter="\t", ndmin=2)
    if values.shape[1] != len(header) or not np.isfinite(values).all():
        raise ValueError(f"Invalid raw motion rows in {path}")
    times, motion = values[:, 0], values[:, 1:]
    if len(motion) < 2 * bins or np.any(np.diff(times) < 0) or times[-1] <= times[0]:
        raise ValueError(f"Invalid timestamps or too few frames for {bins} bins in {path}")
    boundaries = np.linspace(0, len(motion), bins + 1, dtype=int)
    sample = np.empty((bins, 3 * motion.shape[1]), dtype=np.float64)
    for index, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        part = motion[start:end]
        sample[index] = np.concatenate((part.mean(axis=0), part.std(axis=0),
                                        np.abs(np.diff(part, axis=0)).mean(axis=0)))
    columns = [f"{stat}_{column}" for stat in ("mean", "std", "mean_abs_frame_change")
               for column in header[1:]]
    return sample, columns


def _load_records(root, records, frames, feature_set, expected_columns=None,
                  task_set="reaching4", class_names=None):
    """Read each source file once even when several segments use it."""
    if not records:
        raise ValueError("No segments selected")
    buckets = defaultdict(list)
    for output_index, record in enumerate(records):
        buckets[record["path"]].append((output_index, record))
    samples = [None] * len(records)
    columns = expected_columns
    for entries in buckets.values():
        record = entries[0][1]
        if task_set == "all30":
            raw = root / record["path"]
            if feature_set == "temporal_bins":
                sample, header = _bin_full_recording(raw, frames)
            else:
                sample, source_columns = _resample_full_recording(raw, frames, feature_set)
                sample, header = _transform_features(sample, source_columns, feature_set)
            if len(entries) != 1:
                raise ValueError(f"Repeated raw recording in inventory: {raw}")
            samples[entries[0][0]] = sample
            if columns is None:
                columns = header
            if header != columns:
                raise ValueError(f"Inconsistent motion columns in {raw}")
            continue
        processed, raw, peaks = _motion_paths(root, record)
        if feature_set == "hand3":
            with processed.open(encoding="utf-8-sig") as stream:
                header = stream.readline().rstrip("\r\n").split("\t")
                values = np.loadtxt(stream, delimiter="\t", ndmin=2)
            if len(values) % SOURCE_FRAMES:
                raise ValueError(f"Incomplete segment in {processed}")
            values = values.reshape(-1, SOURCE_FRAMES, len(header))
            for output_index, item in entries:
                segment = values[item["segment"]]
                samples[output_index] = _resample(segment, np.arange(SOURCE_FRAMES), frames)
        else:
            with raw.open(encoding="utf-8-sig") as stream:
                header = stream.readline().rstrip("\r\n").split("\t")
                values = np.loadtxt(stream, delimiter="\t", ndmin=2)
            if not header or header[0] != "Timestamp" or values.shape[1] != len(header):
                raise ValueError(f"Unexpected raw motion columns in {raw}")
            selected = _feature_columns(header, feature_set)
            selected_indices = [header.index(column) for column in selected]
            bounds = _boundaries(peaks)
            for output_index, item in entries:
                if item["segment"] >= len(bounds):
                    raise ValueError(f"Missing matching boundary in {peaks}")
                start, end = bounds[item["segment"]]
                if end >= len(values):
                    raise ValueError(f"Boundary outside source motion in {peaks}")
                part = values[start:end + 1]
                segment = _resample(part[:, selected_indices], part[:, 0], frames)
                samples[output_index], header = _transform_features(
                    segment, selected, feature_set)
        if columns is None:
            columns = header
        if header != columns:
            raise ValueError(f"Inconsistent motion columns in {processed}")
    result = np.stack(samples)
    if not np.isfinite(result).all():
        raise ValueError("Non-finite motion values in selected segments")
    if class_names is None:
        class_names = TASK_SETS[task_set]
    labels = np.asarray([class_names.index(record["task"]) for record in records], dtype=np.int64)
    return result, labels, columns


def _scale(train, other):
    scale = np.max(np.abs(train), axis=(0, 1))
    scale[scale == 0] = 1.0
    return train / scale, other / scale, scale


def prepare_data(data_root=DEFAULT_DATA_ROOT, split_path=DEFAULT_SPLIT_PATH,
                 frames=20, feature_set="all", seed=1234123123, scale=True,
                 task_set="reaching4", exclude_tasks=()):
    """Load train/validation as ``(segments, frames, features)``; leave test unread.

    Returns ``(arrays, metadata)``. Arrays contain ``train_x``, ``train_y``,
    ``val_x``, and ``val_y``; labels are integer task indices. With ``scale=True``
    each feature is divided by its training-only maximum absolute value.
    Use ``scale=False`` for a CV baseline that fits its scaler inside each fold.
    ``exclude_tasks`` filters recordings before loading and remaps class labels.
    """
    if frames < 2 or feature_set not in FEATURE_SETS:
        raise ValueError("Require frames >= 2 and a supported feature set")
    if (task_set not in TASK_SETS or
            (task_set == "all30" and feature_set == "hand3") or
            (task_set == "reaching4" and feature_set == "temporal_bins")):
        raise ValueError("Invalid task set and feature set combination")
    excluded = set(exclude_tasks)
    if excluded - set(TASK_SETS[task_set]):
        raise ValueError("Excluded tasks must belong to the selected task set")
    class_names = tuple(name for name in TASK_SETS[task_set] if name not in excluded)
    if not class_names:
        raise ValueError("At least one task must remain")
    root = Path(data_root)
    records, groups = inventory(root, task_set)
    records = [item for item in records if item["task"] in class_names]
    split = subject_split(groups, split_path, seed)
    train = [item for item in records if item["subject"] in split["train"]]
    val = [item for item in records if item["subject"] in split["validation"]]
    train_x, train_y, columns = _load_records(root, train, frames, feature_set,
                                             task_set=task_set, class_names=class_names)
    val_x, val_y, _ = _load_records(root, val, frames, feature_set, columns,
                                   task_set=task_set, class_names=class_names)
    if scale:
        train_x, val_x, factors = _scale(train_x, val_x)
    else:
        factors = None
    metadata = {
        "split": split, "class_names": list(class_names), "excluded_tasks": sorted(excluded),
        "columns": columns,
        "feature_set": feature_set, "frames": frames, "task_set": task_set,
        "scale": factors.tolist() if factors is not None else None,
        "train_shape": list(train_x.shape), "validation_shape": list(val_x.shape),
        "inventory_segments": len(records),
        "inventory_class_counts": dict(Counter(item["task"] for item in records)),
        "train_records": train, "validation_records": val,
        "test_records": [item for item in records if item["subject"] in split["test"]],
        "test_contents_loaded": False,
    }
    return {"train_x": train_x, "train_y": train_y,
            "val_x": val_x, "val_y": val_y}, metadata


def load_test(data_root, metadata):
    """Load the held-out subjects only after the search configuration is frozen."""
    test_x, test_y, _ = _load_records(Path(data_root), metadata["test_records"],
                                     metadata["frames"], metadata["feature_set"],
                                     metadata["columns"], metadata["task_set"],
                                     metadata["class_names"])
    if metadata["scale"] is not None:
        test_x = test_x / np.asarray(metadata["scale"])
    return test_x, test_y


def as_esnas_arrays(x, labels, classes=len(CLASS_NAMES)):
    """Return timestep arrays ``X=(N*T,D)``, ``Y=(N*T,C)`` for ESNAS."""
    if x.ndim != 3 or len(x) != len(labels):
        raise ValueError("Expected one integer label per segment")
    targets = np.repeat(np.eye(classes)[labels][:, None, :], x.shape[1], axis=1)
    return x.reshape(-1, x.shape[2]), targets.reshape(-1, classes)


def as_experiment_data(arrays, classes=len(CLASS_NAMES)):
    """Wrap train/validation arrays for the repository's search engines."""
    from src.algorithms.types import ExperimentData

    train_x, train_y = as_esnas_arrays(arrays["train_x"], arrays["train_y"], classes)
    val_x, val_y = as_esnas_arrays(arrays["val_x"], arrays["val_y"], classes)
    return ExperimentData(train_x, train_y, val_x, val_y, None, None)


def as_svm_arrays(x, labels):
    """Return one flattened feature row and one label per whole segment."""
    if x.ndim != 3 or len(x) != len(labels):
        raise ValueError("Expected one integer label per segment")
    return x.reshape(len(x), -1), labels
