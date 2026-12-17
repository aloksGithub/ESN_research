# CeTI-Age optimization experiments

Run from the repository root with the packages in `requirements.txt` installed.
The current 17-task comparison uses the saved 20/6/6 subject split. The scripts
exclude `e01`–`e05` and `r01`–`r08` in code, leaving 720 training, 216
validation, and 216 held-out test recordings. Each complete task recording is
one example, and each model makes one prediction per recording by averaging
class scores after a three-frame washout. Feature scaling uses training data
only; the held-out test recordings are loaded after model selection.

## Input representation

The current default for `all30` is `--feature-set temporal_bins --frames 20`.
This splits every recording into 20 consecutive equal-count bins and computes
the mean, standard deviation, and mean absolute frame-to-frame change of each
of the 102 motion channels. All source rows contribute, producing **20 × 306**
input arrays per recording. Specify the feature set explicitly when launching
a full run:

```bat
python experiments\ceti-age\esnas.py --task-set all30 --feature-set temporal_bins --frames 20
python experiments\ceti-age\bo.py --task-set all30 --feature-set temporal_bins --frames 20
python experiments\ceti-age\ga.py --task-set all30 --feature-set temporal_bins --frames 20
```

The earlier 2026-12-03 results used `--feature-set all`: **20 × 102** input
arrays obtained by linear interpolation at evenly spaced timestamps. That
representation does not summarize all motion within each interval. All three
scripts retain `--feature-set all` and the other feature choices for separate
experiments. With `--task-set reaching4`, use a feature set other than
`temporal_bins`; that mode has four reaching classes and prepared repetitions.

## Search settings and timing

BO fixes `Input -> Reservoir -> Ridge`. Its default 328-unit seed probe, nine
random proposals, and **290 Bayesian proposals** give 300 candidates × three
predetermined reservoir seeds = **900 scheduled fit slots**. Three
initializations run concurrently per candidate (`--n-jobs 3`), while
candidates are proposed sequentially. A candidate fails if any initialization
fails. Default search bounds are 32–512 units, leak 0.2–1.0, spectral radius
0.2–1.5, input/recurrent connectivity 0.05–0.5, and Ridge penalty 0–0.001.

ESNAS seeds a `Reservoir -> Ridge` model and searches one or two intermediate
nodes from the main-branch grammar. Its 20-member initial population and ten
offspring generations, with one seed probe plus four BO proposals and three
initializations per architecture, give **3,300 nominal fit slots**. It uses
20 parallel architecture workers (`--n-jobs 20`); proposals and seeds within
each worker run sequentially. Stagnation resets can add fit slots. The 320 MB
memory limit is a per-architecture estimate, not a pool-wide cap.

GA-only uses the same data, segment-level evaluator, model grammar, seeded
architecture, three reservoir initializations, 20 architecture workers,
60-second per-initialization timeout, 320 MB per-architecture limit, and
one-to-two-intermediate-node range as ESNAS. Its default 20-member population
and **29 offspring generations** give 20 × 30 × 3 = **1,800 nominal fit slots**.
GA changes architecture and node parameters by crossover and mutation
without Bayesian parameter search. It evaluates 600 architectures at one
parameter setting each; ESNAS now evaluates
220 architecture proposals at five parameter settings each. The larger ESNAS
budget follows the five-repeat timing comparison: ESNAS search averaged
33.9 minutes per repeat, compared with GA's 85.2 minutes. Search time,
successful fits, timeout culling, and evolutionary trajectory can still
differ. The GA report is saved under `results/ceti_age_ga/`.

The two `--timeout 60` settings have different enforcement: BO limits each
parallel batch of three initializations to 60 seconds; ESNAS limits the whole
architecture worker to 60 × 3 × 5 = 900 seconds. This matters if fits time out.

All three scripts print data-loading, search, and total wall time at completion and
save these values in `report.json`. The **search** timer excludes data loading
and final validation/test scoring, so use it for the most direct runtime
comparison. BO's candidate trace records best validation F1 versus elapsed
search time after each candidate. ESNAS records the same after each population
evaluation batch in `search_progress`. Compare progress against time as well
as final test F1, and report actual fit slots and failures. Their model spaces
and nominal fit counts still differ, so time matching alone does not isolate
the optimizer.

After both runs finish, compare their reports with:

```bat
python experiments\ceti-age\compare_runs.py results\esnas_ceti_age\ESNAS_RUN_FOLDER results\ceti_age_bo\BO_RUN_FOLDER
```

The reader checks that task classes, feature set, subject split, and frame
count match. It prints final search time, total time, fit slots, validation
and test F1, plus best validation F1 reached by each method at their shared
elapsed search-time mark. ESNAS's batch checkpoints are coarser than BO's
candidate checkpoints.

Results and checkpoints are written to timestamped directories under
`results/ceti_age_bo/` and `results/esnas_ceti_age/` (ignored by Git). Use
`--no-evaluate-test` while refining the search protocol. The default full run
evaluates the selected model on held-out test subjects once after search.
`--seed` changes the search and reservoir seeds without changing the saved
subject split.

For a bounded check without touching test data:

```bat
python experiments\ceti-age\esnas.py --smoke-test --no-evaluate-test
python experiments\ceti-age\bo.py --smoke-test --no-evaluate-test
python experiments\ceti-age\ga.py --smoke-test --no-evaluate-test
```

## Repeated ESNAS, BO, and GA searches on the larger experiment PC

`repeat_runs.py` pins the 17-task, 20-bin protocol and all three full search
budgets (3,300 nominal fit slots for ESNAS, 1,800 for GA, and 900 scheduled
slots for BO).
It plans ten repeats by default, using distinct search seeds spaced 10,000
apart so their three reservoir seeds do not overlap. Each repeat runs all
three methods, rotates their order, checks their data settings, records source
file hashes, and writes logs plus `summary.csv`/`summary.json` with scores,
pairwise score differences, fit slots, and search time. The selected model in
each full run is scored on the same held-out subjects;
because this test set has already been inspected, interpret the distribution
as exploratory robustness evidence.

Run one **full-budget repeat of all three methods** first to verify runtime and
failure rates, then resume the same batch for the remaining nine repeats:

```bat
python experiments\ceti-age\repeat_runs.py --repeats 10 --max-repeats 1 --output-dir results\ceti_age_repeats\bins20_esnas_bo_ga_ten
python experiments\ceti-age\repeat_runs.py --repeats 10 --resume --output-dir results\ceti_age_repeats\bins20_esnas_bo_ga_ten
```

The runner refuses to overwrite an incomplete run directory and refuses to
resume after the pinned source files or Python executable change. Use
`--dry-run` to review the exact commands without starting work. Use
`--smoke-test` to exercise the batch/resume path with the small search budgets
and no test evaluation. Do not use smoke results as performance estimates.
Existing two-method batches from the earlier runner require their original
script to resume; start a new output directory for this three-method protocol.

## Five-fold subject cross-validation

`cv_runs.py` runs the same ESNAS, BO, and GA settings on five shared outer
folds instead of repeating searches on one fixed test split. It distributes
the 20 older and 12 younger subjects across disjoint outer test groups, then
selects four older and two younger validation subjects from the remaining
people in each fold. Every subject appears in one outer test group. All three
methods receive the same saved `split.json` for a fold, and the runner checks
their subject lists, feature columns, scaling factors, class counts, and array
shapes before including their results. Feature scaling is fitted on that
fold's training subjects only.

The full run uses the existing 17 tasks and 20 temporal bins with 306 input
features. It scores one selected initialization per method and fold. After
every completed fold, `summary.csv` records fold scores and paired
differences. `summary.json` additionally contains the test confusion matrices
and macro F1 pooled across completed test folds. The complete five-fold score
uses each subject's out-of-fold predictions once.

From the repository root on the larger experiment PC, run one full fold and
then continue the same batch:

```bat
python experiments\ceti-age\cv_runs.py --max-folds 1 --output-dir results\ceti_age_cv\bins20_three_methods
python experiments\ceti-age\cv_runs.py --resume --output-dir results\ceti_age_cv\bins20_three_methods
```

Use `--dry-run` to inspect all folds and commands without starting a search.
The runner refuses to resume if its source files, Python executable, dataset
participant list, or fold definitions changed. Search time is reported per
method and fold; it excludes data loading and final testing.

### Five folds with equal candidate counts

To reuse the search seeds from the previous CV run (123 through 40123), run

```bat
python experiments\ceti-age\cv_runs.py --equal-candidates --base-seed 123
```

Each method schedules 1,200 candidates per fold with three initializations
each. BO uses one fixed probe, 39 random points and 1,160 guided iterations.
GA uses 40 individuals and 29 offspring generations. ESNAS uses 20 individuals
and 11 offspring generations with five configurations per chromosome. Both
include the initial population and disable stagnation resets to prevent
extra evaluations. Penalties still count, so successful fits and elapsed
times can differ. Keep both flags when resuming this run.
