# CeTI-Age-Kinematics task-recognition experiments

Status: **data preparation, fixed-model baselines, and exploratory feature
probes complete; optimizer comparisons have not been run**.
This file records the fixed protocol, planned comparisons, and measured results.
Add a run entry and update the results table whenever an experiment finishes.

## Question

Can ESNAS find ESN architectures that recognize daily-motion tasks on people
it has not seen, and does it improve validation performance or search efficiency
over simpler ESN optimization methods? An SVM provides a non-ESN reference.
The dataset paper describes the recordings; it does not supply a task-recognition
benchmark score for this protocol.

Dataset: [CeTI-Age-Kinematics](https://doi.org/10.1038/s41597-025-04818-y),
downloaded under `data/ceti_age_dataset/` (ignored by Git).

## First benchmark: four reaching tasks

Use the authors' processed forward-reach boundaries for `r01` (towel, shoulder
height), `r02` (jacket, shoulder height), `r03` (towel, eye height), and `r07`
(towel, overhead). A segment is one labeled example. The saved processed
right-hand trajectories have 100 frames and 3 position channels. Our main
input uses the same boundaries to extract the raw motion columns, then
interpolates each segment to **20 frames × 102 channels** (51 position, 51
joint-angle). The timestamp is excluded.

The current loader is `ceti-age/data.py`. The fixed, age-stratified split is
`ceti-age/subject_split.json`, seeded with `1234123123`:

| Group | Subjects | Older / younger | Segments | ESN timestep rows at 20 frames |
| --- | ---: | ---: | ---: | ---: |
| Train | 20 | 12 / 8 | 394 | 7,880 |
| Validation | 6 | 4 / 2 | 120 | 2,400 |
| Test | 6 | 4 / 2 | 119 | 2,380 |
| Total | 32 | 20 / 12 | 633 | 12,660 |

These counts reflect the downloaded files; a few recordings have missing or
extra detected segments. The split is by subject, so repetitions from one
person cannot cross groups. `prepare_data()` loads training and validation
motion, and `load_test()` is called only after model selection. Default
max-absolute feature scaling is fitted on training timesteps alone. The SVM
experiment should instead use `scale=False` and fit preprocessing inside its
training/CV pipeline.

For ESNs, reset recurrent state between segments. Train with four one-hot
targets per timestep, average class scores after a fixed washout, and make
**one prediction per segment**. The primary selection and reporting metric is
segment-level macro-F1 over all four tasks; also report accuracy, balanced
accuracy, per-subject scores, and results separately for older and younger
test subjects. Do not select a model or change the protocol using test scores.

## Planned comparisons

1. **Data and fixed-model check.** Confirm shapes, class counts, finite
   values, and subject separation. Fit a simple Reservoir → Ridge ESN and an
   SVM on the same 394 training segments. Use validation to establish whether
   the four tasks are distinguishable before paying for architecture search.
   The SVM gets one flattened 2,040-feature row per segment. This is a
   performance reference, not an equal-cost optimizer comparison.
2. **Fixed-topology optimization.** Keep Reservoir → Ridge and its parameter
   bounds fixed. Compare random hyperparameter search against Bayesian
   optimization. This isolates the value of guided parameter selection.
3. **Architecture optimization.** Use one shared node/edge grammar and
   parameter bounds. Compare random architecture search, GA-only search, and
   ESNAS (GA plus Bayesian tuning). Count every internal BO proposal and every
   timed-out or invalid fit against the budget. The exact implementations and
   search bounds must be written into the run configuration before scores are
   compared. BO-only searches a fixed topology, so interpret it separately
   from methods that can change topology.
4. **Secondary checks, after the main comparison.** Repeat promising methods
   at 100 frames per segment and compare the three-channel hand, 51-position,
   51-angle, and 102-channel inputs. Change one factor at a time and retain
   the same subject split. These checks should not redefine the primary test
   result after seeing test performance.
5. **Harder task set.** Add walking tasks `w01`–`w04` to make an eight-task
   benchmark only after their repetitions have been segmented and checked.
   The runners now accept `--task-set all30`: one complete raw recording/run
   per example, resampled to 20 frames, for 30 classes. This differs from
   the repetition-level four-task benchmark and is a separate protocol;
   no full optimizer result has been recorded for it.

For the optimizer comparison, start with **one pilot run** to measure model
fit times and set a common timeout. The planned main budget is **300 attempted
model fits per optimizer run**, including all reservoir initializations and
BO proposals. Evaluate each candidate with three predetermined initialization
seeds and rank it by mean validation macro-F1; test the first predetermined
initialization of the selected architecture. Run each optimizer three times
with distinct search seeds if the pilot is practical. Use the same machine,
worker count, preprocessing, validation subjects, and candidate timeout.
Report both best validation F1 versus attempted fits and versus wall time, plus
timeouts and invalid-model counts. Record actual budgets if an implementation
cannot stop at exactly 300 fits.

## Results at a glance

`—` means no score has been measured. Validation and test are separate columns;
do not infer test performance from validation alone.

| ID | Experiment | Input | Budget / repeats | Validation macro-F1 | Test macro-F1 | Wall time | Status |
| --- | --- | --- | --- | ---: | ---: | ---: | --- |
| D0 | Loader and split check | 20 × 102 | 633 segments inventoried | — | — | 3.32 s load | Passed |
| B1 | Fixed Reservoir → Ridge | 20 × 102 | One seed, no tuning | 0.4811 | — | 0.85 s fit | Validation only |
| B2 | SVM baseline | 20 × 102 | Default RBF, no tuning | 0.5404 | — | 0.04 s fit | Validation only |
| P1 | CV-selected SVM, shoulder-relative hand | 20 × 3 | 144 configurations, 5 grouped folds | 0.6364 | — | 13.3 s search | Exploratory validation |
| P2 | Best validation SVM among CV top five | 20 × 3 | Same search; C=10 | 0.7439 | — | 0.004 s fit | Selected on validation; optimistic |
| P3 | CV-selected ESN, shoulder-relative hand | 20 × 3 | 9 configurations × 5 folds × 3 seeds | 0.6847 mean across 3 seeds | — | 102 s search | Exploratory validation |
| P4 | Focused 100-frame SVM check | 100 × 3 | 24 configurations, 5 grouped folds | 0.7365 (C=10) | — | 5.9 s search | No improvement over P2 |
| O1 | Random search, fixed topology | 20 × 102 | Pilot, then 300 fits × 3 searches | — | — | — | Planned |
| O2 | Bayesian optimization, fixed topology | 20 × 102 raw channels | Seed probe + 9 random + 90 BO = 300 fit slots/run; repeats to decide | — | — | — | Runner ready; full search pending |
| O3 | Random architecture search | 20 × 102 | Pilot, then 300 fits × 3 searches | — | — | — | Planned |
| O4 | GA-only architecture search | 20 × 102 | Pilot, then 300 fits × 3 searches | — | — | — | Planned |
| O5a | ESNAS (GA + BO), two-generation pilot | 20 × 102 raw channels | 20 population × 3 rounds × 5 BO probes × 3 seeds = 900 nominal fit slots | 0.5812 mean across seeds; 0.5350 selected seed | — | Not fully captured | User-reported terminal output; no test evaluation |
| O5b | ESNAS (GA + BO), expanded search | 20 × 102 raw channels | 20 population × 6 rounds × 5 BO probes × 3 seeds = 1,800 nominal fit slots; matched-budget comparison remains 300 | — | — | — | Runner ready; full search pending |

The O5a terminal output reported 22% failure in each of the two offspring
generations. The selected model was not evaluated on the held-out test set.
The runner now defaults to five generations and evaluates the selected model
on test subjects after validation-based selection. These expanded searches
are exploratory and use a larger fit budget than O2.

## 2026-11-23 — D0, B1, B2 quick probe

Run `envs/main/Scripts/python.exe experiments/ceti_age_baseline_probe.py` on
Windows from the repository root. The repeatable script is
`experiments/ceti_age_baseline_probe.py`; its full local report is
`.cache/ceti_age_baseline_probe.json`. Git revision `32b47c1`, with the
CeTI-Age loader, split, and probe script still uncommitted. Python 3.11.9,
NumPy 1.26.4, scikit-learn 1.6.1, reservoirpy 0.3.13post1. Load time was
3.32 s. No test motion or labels were loaded.

The subject-disjoint 20/6/6 split contains 394 training, 120 validation,
and 119 held-out test segments. Training counts for `r01/r02/r03/r07` are
100/101/95/98; validation counts are 31/30/30/29; test metadata counts are
29/29/30/31. All loaded arrays have finite values and 20 × 102 input shape;
the split has no subject overlap. The test counts came from file inventory,
not from loading test motion.

| Model | Training setup | Validation accuracy | Balanced accuracy | Macro-F1 | Fit / validation predict |
| --- | --- | ---: | ---: | ---: | ---: |
| B1 fixed ESN | Reservoir(328, leak 0.65, spectral radius 0.4, input density 0.05, recurrent density 0.5) → Ridge(1e-5); seed 1234123123; 3-frame washout; train-only channel scaling; one Ridge pass | 0.4917 | 0.4981 | 0.4811 | 0.85 / 0.21 s |
| B2 fixed SVM | Flatten 20 × 102; MaxAbsScaler → RBF SVC(C=1, gamma=scale); no PCA or tuning | 0.5417 | 0.5464 | 0.5404 | 0.04 / 0.02 s |

Confusion matrix rows are true `r01`, `r02`, `r03`, `r07`; columns are
predicted classes in the same order:

```text
ESN   [ 4, 13, 14,  0]  [ 2, 18, 10,  0]  [ 3, 15, 11,  1]  [ 0,  1,  2, 26]
SVM   [ 9, 20,  2,  0]  [ 6, 22,  2,  0]  [ 1, 19,  9,  1]  [ 0,  1,  3, 25]
```

Both fixed models recognize the overhead reach (`r07`) much more reliably
than the three lower-reaching tasks; the latter are often confused with one
another. This is evidence that the four-task problem is partly learnable with
these inputs, but it does not establish an ESN ceiling or predict test-set
performance. Model fitting is cheap on this split, so a small validation-only
parameter/feature pilot is practical before committing to a larger optimizer
comparison. The SVM is a default fixed baseline, not the CeTI-Locomotion
paper's PCA/CV SVM procedure.

## 2026-11-23 — P1–P4 motion representation probes

Run `envs/main/Scripts/python.exe experiments/ceti_age_feature_probe.py` for
the 20-frame SVM search and add `--frames 100 --targeted` for its focused
100-frame check. Run
`envs/main/Scripts/python.exe experiments/ceti_age_esn_feature_probe.py` for
the ESN check. The scripts and full local JSON reports are
`experiments/ceti_age_feature_probe.py`,
`experiments/ceti_age_esn_feature_probe.py`,
`.cache/ceti_age_feature_probe.json`,
`.cache/ceti_age_feature_probe_100.json`, and
`.cache/ceti_age_esn_feature_probe.json`. All used the same saved split and
left test motion unread.

The main useful transform subtracts each frame's right-shoulder XYZ from
right-hand XYZ, leaving **three channels per frame**. This retains hand
motion relative to the shoulder and reduces variation due to absolute body
position. The 20-frame SVM search compared 12 feature representations with
12 fixed scaler/SVC choices each. Five-fold `GroupKFold` kept subjects
disjoint within the 20 training subjects. Only the five highest-CV candidates
were then evaluated on the six validation subjects.

| 20-frame SVM choice | Mean grouped-CV macro-F1 | Validation macro-F1 | Validation accuracy |
| --- | ---: | ---: | ---: |
| CV winner: shoulder-relative hand, MaxAbsScaler, RBF SVC(C=100) | 0.7047 | 0.6364 | 0.6250 |
| Validation winner among CV top five: same representation, RBF SVC(C=10) | 0.6851 | **0.7439** | 0.7333 |
| Right-arm positions, StandardScaler, linear SVC(C=1) | 0.6889 | 0.6722 | 0.6583 |

The C=10 SVM's validation confusion matrix, with true/predicted classes in
`r01/r02/r03/r07` order, is:

```text
[18, 10,  3,  0]
[10, 20,  0,  0]
[ 0,  7, 23,  0]
[ 0,  2,  0, 27]
```

Its per-subject validation macro-F1 spans **0.439–0.828**. The 0.7439 score
is useful for choosing what to investigate next, but it is the best of five
scores inspected on validation and therefore is an optimistic performance
estimate. The strictly CV-selected C=100 candidate reaches 0.6364 on those
validation subjects. Neither score is a test result.

The ESN probe compared nine fixed feature/parameter choices using the same
five subject-disjoint folds and three predetermined reservoir seeds per
choice. The CV winner uses shoulder-relative hand XYZ, Reservoir(128,
spectral radius 0.8, leak 0.65, input density 0.05, recurrent density 0.5)
→ Ridge(1e-5), with train-only channel scaling and a 3-frame washout. Mean
grouped-CV macro-F1 was **0.7097**, up from **0.5492** for the original
102-channel ESN configuration in the same CV check. On validation, its three
seed scores were **0.7076, 0.6854, and 0.6612** (mean **0.6847**), compared
with **0.4811** for the original one-seed baseline. Search time was about
102 seconds; a full-data fit of the selected 128-unit model took about
0.6–0.8 seconds per seed.

At 100 frames, a focused SVM search over shoulder-relative hand and right-arm
positions (24 configurations total) reached **0.7022** mean grouped-CV F1
for its CV winner, and **0.7365** validation F1 for the shoulder-relative
C=10 model. The matching 20-frame figures were 0.7047 and 0.7439, so this
check provides no evidence that retaining 100 frames helps these features.

The strong gain from shoulder-relative coordinates is evidence that feature
representation matters more here than the first fixed-model scores suggested.
It does not yet show whether ESNAS can add value over a tuned SVM or fixed
ESN. The validation subjects have now influenced exploratory choices; freeze
the next comparison protocol before reading test motion.

## Run entry template

Copy this block for each completed run. Preserve the exact configuration and
result path, including failures, so timing and scores can be audited.

```text
### YYYY-MM-DD — ID / run number
- Git revision; machine and Python environment:
- Script/command and result directory:
- Task set; split manifest; feature set; frames; washout:
- Architecture/parameter bounds; optimizer; search seed; initialization seeds:
- Planned/actual attempted fits; successful fits; timeouts; invalid fits; workers:
- Validation: pooled macro-F1, accuracy, balanced accuracy, per-subject results:
- Test (only after selection): pooled macro-F1, accuracy, balanced accuracy,
  per-subject and older/younger results:
- Search time; selected architecture; observations:
```

## Implementation still needed

The data loader, split, exploratory probes, and fixed-topology BO runner are
ready. The BO runner is `experiments/ceti-age/bo.py`; its settings and commands
are in `experiments/ceti-age/README.md`. The full BO search has not been run.
The existing CeTI-Locomotion ESNAS evaluator assumes five classes; the
random-search and architecture-search comparators still need four-class
sequence evaluation and segment metrics.
