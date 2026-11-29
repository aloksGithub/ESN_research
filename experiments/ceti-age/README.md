# CeTI-Age optimization experiments

Run from the repository root in an environment with `requirements.txt`
installed:

```powershell
python experiments/ceti-age/bo.py
```

## Fixed-topology BO (`O2`)

The default fixed-topology BO comparison uses the four reaching tasks. It
uses the repository's `ESN_BO` optimizer and keeps the architecture
`Input(102) -> Reservoir -> Ridge(4)` fixed. Each input frame uses all 102
original motion channels (51 positions and 51 joint angles), without derived
features or channel selection. Segments are resampled to 20 frames. There are
394 training segments and 120 validation segments from different subjects.
One prediction is made per segment by averaging readout scores after a
3-frame washout. Each original channel is scaled by its training-only maximum
absolute value; the held-out test data uses those same factors.

Both runners accept `--task-set all30`. This selects all 30 dataset task
codes and makes one example from each complete raw recording/run, resampled
to 20 frames. It yields 979 training, 291 validation, and 293 held-out test
recordings on the same saved subject split, with 30 output classes. The
default `--task-set reaching4` keeps the original 394/120/119 prepared
reaching-repetition examples and four output classes. The `all30` mode includes
calibration `c01` and has more recordings for some tasks, notably door tasks;
macro-F1 weights classes equally. Scores between task sets reflect different
example definitions as well as different numbers of classes.

Both runners accept `--feature-set`. The default `all` preserves the raw
102-channel comparison. For an engineered three-channel input motivated by
the earlier feature probe, use:

```powershell
python experiments/ceti-age/bo.py --feature-set hand_relative_shoulder
python experiments/ceti-age/esnas.py --feature-set hand_relative_shoulder
```

Other choices are `hand_relative_pelvis`, `right_arm_from_start`, `right_arm`,
`right_positions`, `hand_raw`, `positions`, `angles`, and the processed `hand3` input for
`reaching4` only. The same representation is used for training, validation,
and final test; derived differences are computed before scaling, and scaling
uses training data only. The selected feature set and its column names are
saved in each run's configuration and data summary. Each feature set is a
separate exploratory comparison; the existing raw-input runs used `all`.

```powershell
python experiments/ceti-age/bo.py --task-set all30
python experiments/ceti-age/esnas.py --task-set all30
```

The default search probes the 328-unit raw-input baseline model, then makes
9 random and 90 Bayesian proposals: **100 candidates x 3 predetermined
reservoir initializations = 300 scheduled model fits**. Each candidate's
fitness is its mean validation macro-F1 across all three seeds. A candidate
fails if any seed fails or times out. BO proposals are sequential; `--n-jobs`
controls parallel initialization fits within one proposal. The selected
model is the first predetermined initialization of the winning candidate,
not whichever initialization happened to score highest.

The optimized parameters and default bounds are:

| Parameter | Bounds |
| --- | ---: |
| Reservoir units | 32–512 (integer) |
| Leak rate | 0.2–1.0 |
| Spectral radius | 0.2–1.5 |
| Input connectivity | 0.05–0.5 |
| Recurrent connectivity | 0.05–0.5 |
| Ridge penalty | 0–0.001 |

The random-search comparator should use exactly these topology, bounds,
preprocessing, seeds, and fit budget. Defaults are exploratory; freeze them
before a formal comparison. Results, configuration, candidate trace, and the
optimizer checkpoint go to `results/ceti_age_bo/<timestamp>/`, which is
ignored by Git. Full runs evaluate the selected model once on the six held-out
test subjects after BO selection and print test macro-F1. Use
`--no-evaluate-test` to leave test recordings unread. `--seed` changes the BO
random stream and reservoir seeds without changing the saved subject split.

For a quick check of the whole search path without touching test data:

```powershell
python experiments/ceti-age/bo.py --smoke-test --max-units 328
```

The smoke test uses three candidates and one initialization each. For a
three-seed check of the seeded model only:

```powershell
python experiments/ceti-age/bo.py --random-points 0 --iterations 0 --num-evals 3 --n-jobs 3 --max-units 328
```

## ESNAS architecture search (`O5`)

```powershell
python experiments/ceti-age/esnas.py
```

ESNAS uses the same selected task set, saved 20/6/6 subject split, 20 frames,
train-only max-absolute scaling, 3-frame washout, and segment-level macro-F1
as BO. Both default to 102 raw input columns; `--feature-set` changes the
input representation in either runner. With the default task set, both experiments
train on 394 segments, select on 120 validation segments, and leave the 119
held-out test segments for final evaluation after model selection. They use
the same three predetermined reservoir seeds per candidate and keep the first
seed's model.

The default ESNAS search seeds one Reservoir → Ridge architecture and lets
the GA search one or two intermediate nodes with the repository's full
main-branch node grammar. It uses a 20-member population, five generations
after the initial population, and one initial probe plus four Bayesian
proposals per architecture. With three reservoir initializations per probe,
this is **1,800 nominal fit slots** (20 × 6 rounds × 5 probes × 3 seeds).
This exploratory ESNAS default exceeds the BO runner's 300 scheduled fits.
A stagnation reset can add work, so the report records the actual count.
The estimated per-architecture memory limit defaults
to 128 MB for `reaching4` and 320 MB for `all30`, so the 328-unit seed model
fits both datasets. It does not cap total pool memory. `--timeout 60` allows 60 seconds per
initialization; the architecture-worker deadline scales with all five BO
probes and three seeds.

`--n-jobs 20` runs up to 20 architecture/BO workers concurrently within each
population. The five BO probes and three initializations inside each worker
run sequentially. Generations are also sequential because each depends on
the previous population. Results and checkpoint go to
`results/esnas_ceti_age/<timestamp>/`, ignored by Git. This runner performs
one search; repeat it with distinct `--seed` values to assess variability.
Full runs print the selected model's held-out test macro-F1 and save the full
test metrics in `report.json`; use `--no-evaluate-test` to skip that step.

A bounded two-worker smoke check of the full GA/evaluation path is:

```powershell
python experiments/ceti-age/esnas.py --smoke-test
```

It runs eight small one-seed fits and does not read test data.
