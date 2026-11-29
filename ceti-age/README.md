# CeTI-Age-Kinematics experiment inputs

The downloaded dataset lives under `data/ceti_age_dataset/`; the loader
resolves that path from the repository root by default.

`data.py` offers two task sets. The default `reaching4` uses the four reaching
tasks with author-provided repetition boundaries: `r01`, `r02`, `r03`, and
`r07`. Each repetition is a labeled example. The optional `all30` uses every
task code in the dataset, including calibration `c01`; each raw recording/run
is one labeled example because the other tasks lack comparable prepared
repetition boundaries. The same subject split is used in both modes. These
are different example definitions, so scores across the two modes are not a
controlled comparison of task count alone.

Both experiment runners default to all 102 raw motion channels, excluding the
timestamp, resampled to 20 frames per example. `feature_set` also accepts:

| Value | Per-frame input |
| --- | --- |
| `positions`, `angles` | The corresponding 51 raw channels. |
| `right_arm`, `right_positions` | Right upper-body channels, with or without angles. |
| `hand_raw` | Right-hand XYZ from the raw recording (3 channels; useful control for relative hand inputs). |
| `hand_relative_shoulder` | Right-hand XYZ minus right-shoulder XYZ (3 channels). |
| `hand_relative_pelvis` | Right-hand XYZ minus pelvis XYZ (3 channels). |
| `right_arm_from_start` | Right upper-body channels minus their first frame in each example. |
| `hand3` | Author's processed right-hand XYZ (3 channels; `reaching4` only). |

The engineered differences are computed before scaling. Raw recordings with
repeated timestamps are interpolated using their last row at that time.

Experiment scripts import `data.py` and call `prepare_data()` directly. It
uses the saved, age-stratified 20/6/6 subject split in
`ceti-age/subject_split.json`. `prepare_data()` loads training and validation
motion only; call `load_test()` after model selection.
The default train-only max-absolute scaling suits ESN experiments. For SVM
cross-validation, pass `scale=False` and fit a scaler inside each training fold.

```python
import sys
from pathlib import Path

sys.path.insert(0, str(Path("ceti-age").resolve()))
from data import (DEFAULT_DATA_ROOT, prepare_data, as_esnas_arrays,
                  as_experiment_data, as_svm_arrays, load_test)

arrays, info = prepare_data(task_set="reaching4",
                            feature_set="hand_relative_shoulder")
classes = len(info["class_names"])
train_x, train_y = as_esnas_arrays(arrays["train_x"], arrays["train_y"], classes)
val_x, val_y = as_esnas_arrays(arrays["val_x"], arrays["val_y"], classes)
# Both ESNAS arrays have one row per frame, with one-hot target columns.
search_data = as_experiment_data(arrays, classes)
# search_data is the repository's ExperimentData container; testX/testY are None.

svm_x, svm_y = as_svm_arrays(arrays["train_x"], arrays["train_y"])
# SVM arrays have one row and one integer target per segment.

# For all tasks, call prepare_data(task_set="all30") and use its 30 class names.
# Only after selection:
test_x, test_y = load_test(DEFAULT_DATA_ROOT, info)
```

The caller must keep each segment separate when resetting or scoring a
reservoir: a flattened ESNAS matrix alone does not mark segment boundaries.
Use `info["frames"]` to recover those boundaries. Predict one task per segment
and compute segment-level macro-F1. The `experiments/ceti-age` BO and ESNAS
runners use class-aware metrics for either task set.
