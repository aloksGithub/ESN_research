# CeTI-Age-Kinematics task-recognition experiments

Status: **data preparation, fixed-model baselines, feature probes, and two
paired ESNAS/BO runs on the reduced 17-task set completed**.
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
| R1 | ESNAS, 17 tasks excluding `e`/`r` | 20 interpolated frames × 102 raw channels | 1,800 nominal fit slots; one run | 0.6884 selection mean; 0.6534 selected seed | **0.7145** | Not captured | User-reported completed run |
| R2 | Fixed-topology BO, same 17 tasks | 20 interpolated frames × 102 raw channels | 300 scheduled fit slots; one run | 0.6779 selection mean; 0.7046 selected seed | **0.6319** | Not captured | User-reported completed run |
| R3 | ESNAS, reduced 17 tasks | 20 interpolated frames × 102 raw channels | 1,800 nominal fit slots | 0.7011 selection mean; 0.6994 selected seed | **0.6622** | 1,834.2 s search | User-reported completed run |
| R4 | Fixed-topology BO, reduced 17 tasks | 20 interpolated frames × 102 raw channels | 900 scheduled fit slots | 0.6905 selection mean; 0.7017 selected seed | **0.6480** | 3,438.5 s search | User-reported completed run |
| R5 | ESNAS, reduced 17 tasks | 20 temporal bins × 306 features | 1,800 nominal fit slots; one run | 0.7957 selection mean; 0.7945 selected seed | **0.7155** | 3,429.8 s search | User-reported completed run |
| R6 | Fixed-topology BO, same 17 tasks | 20 temporal bins × 306 features | 900 scheduled fit slots; one run | 0.7739 selection mean; 0.7873 selected seed | **0.7027** | 3,663.3 s search | User-reported completed run |
| R7 | GA-only, same 17 tasks | 20 temporal bins × 306 features | 1,800 nominal fit slots; one run | 0.8029 selection mean; 0.7963 selected seed | **0.7771** | 3,227.6 s search | User-reported completed run |
| R8a | ESNAS, 17 tasks | 20 temporal bins × 306 features | 1,800 nominal fit slots; five repeats | — | **0.7319 ± 0.0223** | 33.9 min mean search/repeat | User-reported completed batch |
| R8b | Fixed-topology BO, same tasks | 20 temporal bins × 306 features | 900 scheduled fit slots; five repeats | — | **0.7276 ± 0.0186** | 60.4 min mean search/repeat | User-reported completed batch |
| R8c | GA-only, same tasks | 20 temporal bins × 306 features | 1,800 nominal fit slots; five repeats | — | **0.7353 ± 0.0202** | 85.2 min mean search/repeat | User-reported completed batch |
| R9a | ESNAS, 17 tasks, 10 generations | 20 temporal bins × 306 features | 3,300 nominal fit slots; five repeats | — | **0.7408 ± 0.0112** | 74.5 min mean search/repeat | User-reported completed batch |
| R9b | Fixed-topology BO, same tasks | 20 temporal bins × 306 features | 900 scheduled fit slots; five repeats | — | **0.7276 ± 0.0186** | 60.3 min mean search/repeat | User-reported completed batch |
| R9c | GA-only, same tasks | 20 temporal bins × 306 features | 1,800 nominal fit slots; five repeats | — | **0.7339 ± 0.0147** | 85.3 min mean search/repeat | User-reported completed batch |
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
| O5b | ESNAS (GA + BO), expanded search | 20 × 102 raw channels | 20 population × 6 rounds × 5 BO probes × 3 seeds = 1,800 nominal fit slots; matched-budget comparison remains 300 | — | — | — | Historical plan; see R1–R4 |

The O5a terminal output reported 22% failure in each of the two offspring
generations. The selected model was not evaluated on the held-out test set.
At that stage, the runner defaulted to five generations and evaluated the
selected model on test subjects after validation-based selection. These expanded searches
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

## 2026-12-03 — R1/R2, reduced 17-task runs

The user ran ESNAS followed by BO on a separate Windows PC. The supplied
startup screenshot confirms this command (with the scripts' default
`--frames 20`):

```bat
python experiments\ceti-age\esnas.py --task-set all30 --feature-set all && python experiments\ceti-age\bo.py --task-set all30 --feature-set all
```

Both startup lines report `feature_set=all`, 20 frames, 102 input columns,
and 17 tasks. Thus both runs used 20 interpolated samples of each raw
motion channel, **not** the 306-feature temporal-bin statistics in the
previously suggested command. The full `config.json` and `report.json` files
are not present in this workspace, so search time, exact attempted-fit
counts, selected architectures, and per-class metrics have not been verified
here. Other settings below are the defaults in revision `418278f`.

The startup lines confirm **17 classes**, 14,400 training rows and 4,320
validation rows at 20 frames per recording, corresponding to 720 training
and 216 validation recordings. The loader excludes `e01`–`e05` and
`r01`–`r08` in code. It uses the saved age-stratified 20/6/6 subject split
(`1234123123`); the held-out partition has 216 recordings. The `all`
representation scales each of 102 raw channels using training data only.
The scripts optimize recording-level macro-F1, average scores after a
3-frame washout, and evaluate the first predetermined initialization of the
selected model once on the held-out test subjects.

| Run | Selection mean validation macro-F1 | Selected-seed validation macro-F1 | Held-out test macro-F1 | Terminal result directory |
| --- | ---: | ---: | ---: | --- |
| R1 ESNAS | 0.6884 | 0.6534 | **0.7145** | `results/esnas_ceti_age/20261203_142014_975819` |
| R2 BO | 0.6779 | 0.7046 | **0.6319** | `results/ceti_age_bo/20261203_144602_321379` |

Under the committed defaults, both searches use seed `1234123123`, three
predetermined reservoir initializations per candidate, a 60-second timeout
per initialization, and one Ridge fit pass. ESNAS uses a 20-member
population, five offspring generations, one seed probe plus four BO proposals
per architecture, 1–2 intermediate nodes, 20 architecture workers, and a
320 MB estimated per-architecture memory limit. Its nominal budget is
**1,800 fit slots** before any stagnation resets. Its seed architecture is
`Input(102) -> Reservoir(328, lr=0.65, sr=0.5, input/recurrence connectivity
0.05/0.5) -> Ridge(17, penalty=1e-5)`. The screenshot confirms five offspring
generations and a 5% failure rate in generation 5, but not the overall
attempted-fit count or failure rate.

BO fixed the topology to `Input(102) -> Reservoir -> Ridge(17)` and used a
seed probe, nine random proposals, and 90 Bayesian proposals: **100
candidates, 300 scheduled fit slots**, with three concurrent initialization
workers. Its seed model had 328 units, leak 0.65, spectral radius 0.4,
input/recurrent connectivity 0.05/0.5, and Ridge penalty `1e-5`. The search
bounds were 32–512 units, leak 0.2–1.0, spectral radius 0.2–1.5, both
connectivities 0.05–0.5, and Ridge penalty 0–0.001.

ESNAS's test macro-F1 exceeded BO's by **0.0826** in these two runs on the
same input representation. Their search budgets and model spaces differ,
and each method has one search run. The selected-seed validation
scores rank the methods in the opposite order to their test scores, so the
observed test gap does not yet establish a stable advantage for ESNAS.

## 2026-12-04 — validation-only design check before repeats

The local code audit confirms that the split is by subject, feature scaling
uses training data only, both searches score one prediction per recording,
and each candidate is ranked by mean validation macro-F1 across three fixed
reservoir seeds. The 17 retained classes are imbalanced in training: some
have 20 recordings, others 40, and four have 100. Macro-F1 gives classes
equal weight at evaluation, while the Ridge fit sees more rows from the
frequent classes.

On the same 720/216-recording, 20-frame, 102-column input, a local
validation-only check fitted each search's fixed starting architecture at
seeds `1234123123`, `1234124123`, and `1234125123`:

| Fixed model | Validation macro-F1 by seed | Mean |
| --- | --- | ---: |
| ESNAS starting Reservoir(328, sr=0.5) -> Ridge | 0.6511, 0.6657, 0.6357 | 0.6508 |
| BO starting Reservoir(328, sr=0.4) -> Ridge | 0.6308, 0.6909, 0.6521 | 0.6579 |
| Untuned RBF SVM(C=1) on flattened, train-scaled input | 0.6200 | 0.6200 |

The ESNAS search improved mean validation F1 by about 0.038 over its fixed
starting architecture; BO improved by about 0.020 over its own. These are
validation comparisons on the same subjects used for search, not independent
generalization estimates. No test data was loaded for this check.

Those ESNAS and BO runs were **not an equal-budget algorithm comparison**:
1,800 versus 300 nominal fit slots, different model spaces and parameter
bounds, and different timeout enforcement. BO limits a parallel batch of
three initializations to 60 seconds; ESNAS limits a whole architecture worker
containing up to 15 sequential fits to 900 seconds, so its nominal
`--timeout 60` is not a strict per-fit deadline. ESNAS stagnation resets can
also raise its actual fit count above 1,800. Repeating those settings
can measure search-seed variability, but cannot isolate optimizer quality.

The same six test subjects have already informed protocol discussion. More
test evaluations on that split should be treated as exploratory robustness
checks. For a stronger comparison, freeze the task set, input representation,
split, metric, seed list, and search budget before running; report the
distribution over search seeds, per-subject test results, actual fit counts,
timeouts, and wall time. A new outer subject split or nested group validation
would be needed for a fresh generalization estimate.

## 20 temporal bins — runtime-aware comparison protocol

The ESNAS and BO runs use `--task-set all30 --feature-set
temporal_bins --frames 20`. This retains the same 17 classes and saved
20/6/6 subject split, but each recording now contributes mean, standard
deviation, and mean absolute frame-to-frame change for every raw motion
channel in each of 20 equal-count bins. The input is **20 × 306** and uses
all original frames rather than 20 interpolated snapshots. These are new
experiments; the R1/R2 scores above are for `feature_set=all` and should not
be relabeled as temporal-bin results.

For R5–R7, ESNAS used 1,800 nominal fit slots and 20 parallel architecture workers.
BO now defaults to one seed probe, nine random proposals, and **290 Bayesian
proposals**: 300 candidates × three initialization seeds = **900 scheduled
fit slots**, with three parallel initialization workers per candidate. Both
reports will print and save data-loading, search, and total wall time. BO
records best validation F1 versus search time after each candidate; ESNAS
records it after each population evaluation batch. Compare both final scores
and progress per search minute, alongside actual evaluated/penalized
proposals and timeouts. The differing model spaces and timeout enforcement
remain design limits. `experiments/ceti-age/compare_runs.py` checks that the
two saved reports use matching data and prints their final and shared-time
comparison. R5–R7 below are full runs reported from the other PC.

For a high-repeat follow-up, `experiments/ceti-age/repeat_runs.py` now plans
ten temporal-bin repeats, each containing ESNAS, BO, and GA-only searches with
the same base seed. It rotates method order and saves a report per method.
Run one full-budget repeat with `--max-repeats 1`, inspect runtime and failures,
then resume the pinned batch for the remaining nine. This checks practicality
before committing the other-PC experiment to the whole batch. Earlier local
smoke pairs covered ESNAS and BO; the R5–R7 full runs were executed on the
other PC as separate commands, outside the repeat runner.

## 2026-12-04 — R3/R4, second raw-input run with larger BO budget

The supplied startup screenshot confirms the actual command used on the
other Windows PC:

```bat
python experiments\ceti-age\esnas.py --task-set all30 --feature-set all && python experiments\ceti-age\bo.py --task-set all30 --feature-set all
```

Both startup lines show **17 classes, 20 frames, and 102 input columns**.
These runs therefore repeat the raw-interpolated representation used in
R1/R2; the 20-bin, 306-feature protocol described above has **not** had a
full search run yet. BO used its new 300-candidate/900-fit-slot budget, while
ESNAS retained 1,800 nominal fit slots. The full reports are on the other
computer, so selected architectures, per-subject scores, and actual ESNAS
fit counts are not available in this workspace.

| Run | Selection mean validation F1 | Selected-seed validation F1 | Held-out test F1 | Search / total time | Result directory |
| --- | ---: | ---: | ---: | ---: | --- |
| R3 ESNAS | 0.7011 | 0.6994 | **0.6622** | 1,834.2 / 1,857.6 s | `results/esnas_ceti_age/20261204_001207_863222` |
| R4 BO | 0.6905 | 0.7017 | **0.6480** | 3,438.5 / 3,464.8 s | `results/ceti_age_bo/20261204_004308_817774` |

ESNAS's test macro-F1 was **0.0142** higher; BO's search took **1.87 times**
as long, about 26.7 minutes more. The ESNAS screenshot reports a 23% failure
rate in generation 5 only; it does not establish the whole-run failure rate.
These runs share input and subjects but still have different model spaces,
nominal fit counts, and timeout enforcement. The test scores have already
been inspected, so any further tuning on this split is exploratory. Neither
command supplied `--seed`, so both paired runs used the scripts' default
search seed `1234123123`, assuming the same committed configuration. R1 and
R3 therefore are **not independent search-seed repeats**; their different
ESNAS test scores (0.7145 versus 0.6622) can arise from load-sensitive
timeout culling. ESNAS evaluates architecture workers concurrently with a
wall-clock deadline. System load can change which workers finish in time;
penalizing different architectures changes the GA population and later
search trajectory even with the same random seed. The generation-5 failure
rates shown for R1 and R3 were 5% and 23%, respectively. Those rates include
invalid architectures and other failures as well as timeouts, so they do not
measure the timeout contribution on their own. The user identified timeout
culling as a source of run-to-run nondeterminism; comparing the saved traces
and configurations would help quantify its effect.

## 2026-12-04–05 — R5–R7, 20 temporal bins

The user ran ESNAS, BO, and then GA-only on the other Windows PC. The ESNAS
startup line confirmed 14,400 training rows and 4,320 validation rows, each
with 306 input features: 20 bins per recording, 17 included tasks, and 20
architecture workers. BO used the same temporal-bin protocol. GA's script
defaults to `all30`, 20 temporal bins, 20 workers, a population of 20, and
29 generations; its screenshot contains only the end of the run, so its
startup configuration and subject split should be checked against its saved
`config.json` before treating this as a fully verified paired comparison.
The commands did not use the three-method repeat runner.

| Run | Selection mean validation F1 | Selected-seed validation F1 | Held-out test F1 | Data load / search / total time |
| --- | ---: | ---: | ---: | ---: |
| R5 ESNAS | 0.7957 | 0.7945 | **0.7155** | 210.4 / 3,429.8 / 3,740.6 s |
| R6 BO | 0.7739 | 0.7873 | **0.7027** | 129.5 / 3,663.3 / 3,825.6 s |
| R7 GA-only | 0.8029 | 0.7963 | **0.7771** | 206.5 / 3,227.6 / 3,536.8 s |

GA's test F1 exceeded ESNAS by 0.0616 and BO by 0.0744 in these runs. Its
search took about 3.4 minutes less than ESNAS and 7.3 minutes less than BO.
ESNAS and GA have the same 1,800 nominal fit slots; BO has 900 scheduled
slots, so wall time is the more useful resource comparison here. GA's final
two generation lines showed 50% and 20% failure, respectively, but those are
not whole-run failure rates. The GA result directory is
`results/ceti_age_ga/20261205_152231_429522` on the other PC. Full reports
are unavailable in this workspace, so actual fit counts, timeout totals,
architectures, and per-subject scores have not been compared. One run per
method cannot establish a reliable ranking, particularly because ESNAS and
GA cull slow architectures under load-sensitive timeouts. Repeated searches
with varied seeds and the same frozen data protocol are the next check;
because the held-out test split has already informed choices, these results
remain exploratory.

## 2026-12-07 — R8, five paired repeats

The user completed five repeats with `experiments/ceti-age/repeat_runs.py`
on the other Windows PC. Each repeat ran ESNAS, fixed-topology BO, and GA-only
on the same 17 tasks, saved subject split, and 20-bin, 306-feature input.
The batch used five-generation ESNAS (1,800 nominal fit slots), 300-candidate
BO (900 scheduled fit slots), and 29-generation GA (1,800 nominal fit slots).
The result directory reported in the terminal was
`results/ceti_age_repeats/20261207_003510_907284`.

| Method | Mean held-out test macro-F1 | SD across five repeats | Mean search time per repeat |
| --- | ---: | ---: | ---: |
| ESNAS | **0.7319** | 0.0223 | 33.9 min |
| BO | **0.7276** | 0.0186 | 60.4 min |
| GA-only | **0.7353** | 0.0202 | 85.2 min |

Paired test-F1 differences were ESNAS minus BO **+0.0043** (SD 0.0314),
ESNAS minus GA **−0.0034** (SD 0.0329), and GA minus BO **+0.0077**
(SD 0.0369). These small mean gaps are not decisive with five repeats.
Search times are per-method means across repeats and exclude data loading
and final test evaluation. The screenshot gives aggregate values only; the
per-repeat scores, validation scores, actual fit counts, and timeout totals
remain in the batch reports on the other PC.

The next exploratory ESNAS search increased only its offspring generations
from five to ten. With population 20, five BO evaluations per architecture,
and three reservoir initializations per BO evaluation, that raised its
nominal budget from 1,800 to **3,300 fit slots** (220 architecture proposals).
BO and GA budgets remained at 900 and 1,800 slots. R9 below records the
completed ten-generation batch. Prior inspection of the held-out test set
means this comparison remains exploratory.

## 2026-12-08 — R9, five paired repeats with ten-generation ESNAS

The user-reported batch summary is at
`results/ceti_age_repeats/20261208_004737_148858/summary.csv` on the run PC.
The run used the same 17 tasks and 20 temporal bins with 306 features as R8.
ESNAS used ten offspring generations (3,300 nominal fit slots); BO and GA
retained their 900 and 1,800-slot budgets.

| Method | Held-out test macro F1, mean ± SD | Mean search time per repeat |
| --- | ---: | ---: |
| ESNAS | **0.7408 ± 0.0112** | 74.5 min |
| Fixed-topology BO | 0.7276 ± 0.0186 | 60.3 min |
| GA-only | 0.7339 ± 0.0147 | 85.3 min |

Paired test-F1 differences were ESNAS minus BO **+0.0132** (SD 0.0217),
ESNAS minus GA **+0.0069** (SD 0.0162), and GA minus BO **+0.0062**
(SD 0.0321). ESNAS had the highest mean test F1 in this batch, with a shorter
mean search time than GA and a longer one than BO. Relative to R8, its mean
test F1 increased by 0.0089 and its mean search time increased by 40.6 minutes
per repeat. The small paired differences and five repeats do not establish a
reliable ranking; the change from R8 cannot be attributed solely to the
additional generations because the searches are stochastic and timeout culling
depends on system load. Search times exclude data loading and final testing.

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

## Remaining comparisons

The random-search comparator in the original plan has not been implemented.
The GA-only runner is available at `experiments/ceti-age/ga.py` for the
17-task protocol; R7 and R8 record completed results. Its default
20-person population, 29 offspring generations, and three initialization
seeds give 1,800 nominal fit slots, compared with ESNAS's new 3,300-slot
budget before stagnation resets. Both use the same architecture grammar and
segment-level evaluator. Compare recorded fit slots, penalties, and wall time
as well as F1 because the two search strategies can spend their budgets
differently. R1 and R2 use different search budgets and are exploratory;
additional search seeds remain open work.
