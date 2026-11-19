# CeTI-Locomotion experiment log

Last updated: 2026-11-19.

This log records the experiments run during the CeTI investigation, their
results, and the changes made in response. Entries follow the order of the
investigation; individual run dates are not assigned where they were not saved.

**Evidence:** local run outputs were removed when the investigation was paused
on 2026-11-19. References to `results/` below record the original artifact
paths; those files are no longer present. Results run on the other PC are
labeled **user-reported**; their complete reports and configurations have not
been collected in this workspace. Approximate numbers remain approximate.
The later handcrafted searches are documented in
[HANDCRAFTED_SEARCH.md](HANDCRAFTED_SEARCH.md),
[COMPLEX_SEARCH.md](COMPLEX_SEARCH.md), and
[FRAME_100_COMPARISON.md](FRAME_100_COMPARISON.md).

## Results at a glance

| Experiment | Training data | Evaluation | Macro-F1 | Evidence |
|---|---|---|---:|---|
| Paper SVM reference | Full development cohort, 100 frames/segment | Paper's test subjects | 0.85 | Published Table 2 |
| Fixed Reservoir 2000 + Ridge pilot | 200 segments, 4,000 timestep rows | Our complete test holdout | 0.7000 +/- 0.0360 | Local, five seeds |
| Fixed IPReservoir 1500 + Ridge pilot | 200 segments, 4,000 rows | Our complete test holdout | 0.6712 +/- 0.0152 | Local, five seeds |
| Original ESNAS | 200 segments, 4,000 rows | Our complete test holdout | Approximately 0.716 mean | User-reported, five complete searches |
| Revised ESNAS, larger validation set | 200 segments, 4,000 rows | Our complete test holdout | 0.682 | User-reported, one search |
| SVM, full development cohort | All segments from 40 subjects, 20 frames/segment | Our complete test holdout | Approximately 0.85 | User-reported |
| SVM, small training pool | 200-segment pool, 20 frames/segment | Our complete test holdout | Approximately 0.74 | User-reported |
| Fixed ESN learning curve, smallest set | 200 segments, 4,000 rows | All 964 validation segments | 0.7700 +/- 0.0124 | Local, three seeds |
| Fixed ESN learning curve, middle set | 500 segments, 10,000 rows | All 964 validation segments | 0.8187 +/- 0.0090 | Local, three seeds |
| Fixed ESN learning curve, largest set | 1,000 segments, 20,000 rows | All 964 validation segments | 0.8492 +/- 0.0035 | Local, three seeds |
| ESNAS with 10,000 training rows | 500 segments | Our complete test holdout | Approximately 0.79 | User-reported, one search; raw report not collected |
| ESNAS, increased BO and five searches | 500 segments, 10,000 rows | Our complete test holdout | **0.797127 +/- 0.009779** | Complete five-repeat report pasted by user; 17.89 search hours total |
| SVM, matched 500-segment pool | 500-segment pool, 20 frames/segment | Our complete test holdout | 0.813951 | User-provided console screenshot; selected fold 6 |
| ESNAS, 3-4 intermediate nodes | 500 segments, 20 frames/segment | Our complete test holdout | 0.792794 +/- 0.009975 | User-reported, five searches |
| Handcrafted simple ESN, 20 frames | 500 segments | Our complete test holdout | 0.807317 | Validation-selected from 100 candidates |
| Handcrafted complex ESN, 20 frames | 500 segments | Our complete test holdout | 0.800140 | Validation-selected from 100 candidates |
| Handcrafted simple ESN, 100 frames | 500 segments | Our complete test holdout | 0.749872 | Frozen candidate replay; validation-selected |
| Handcrafted complex ESN, 100 frames | 500 segments | Our complete test holdout | 0.806423 | Frozen candidate replay; validation-selected |
| SVM, matched 500-segment pool | 500 segments, 100 frames/segment | Our complete test holdout | 0.800587 | Local matched run; selected fold 10 |

Values with `+/-` are means and sample standard deviations across reservoir
initializations or independent searches, as indicated in each row. They are
not confidence intervals or uncertainty across subject splits.
**Validation and test scores in this table must not be treated as equivalent.**

## Common data and evaluation protocol

- Dataset: `ceti/CeTI-Locomotion/`, containing 4,672 processed motion segments
  from 50 subjects. The external dataset is gitignored.
- Five classes: `gaitNormal`, `gaitFast`, `gaitNormalBackpack`,
  `gaitNormalBottleCrate`, and `sts`.
- Full input width: 102 channels, representing 17 points with three position
  and three angle values each. The reduced `leg6` option uses bilateral hip
  flexion, knee flexion, and ankle dorsiflexion.
- `--frames 20` means 20 interpolated frames **per complete segment, not 20 Hz**.
  The paper's representation has 100 frames per segment. Interpolation follows
  the supplied code's grid, which excludes the final source endpoint.
- Row counts depend on model format: an ESN receives one row per frame and
  five one-hot targets per row. The SVM receives one row per complete segment,
  with 2,040 flattened features at 20 frames (10,200 at 100 frames) and one
  class label. Thus the small SVM pool has 200 sample rows, while the same
  recordings give an ESN 4,000 timestep rows at 20 frames.
- Shared subject split: 30 training subjects, 10 validation subjects, and
  10 test subjects, generated with seed `1234123123`. These groups contain
  2,793, 964, and 915 segments respectively. The original
  `results/ceti_timing/subject_split.json` was removed with the run outputs;
  the subject IDs are retained below.
- Our test IDs are explicit and reproducible, **not the recovered original
  paper test IDs**. Copy the manifest when transferring the experiment to
  another PC; a different subject split changes the comparison.
- Test subjects: `sub-K101`, `sub-K19`, `sub-K27`, `sub-K31`, `sub-K50`,
  `sub-K53`, `sub-K74`, `sub-K82`, `sub-K90`, and `sub-K97`.
- Validation subjects: `sub-K14`, `sub-K18`, `sub-K33`, `sub-K37`, `sub-K39`,
  `sub-K49`, `sub-K60`, `sub-K67`, `sub-K8`, and `sub-K9`.
- Training subjects: `sub-K0`, `sub-K1`, `sub-K10`, `sub-K13`, `sub-K15`,
  `sub-K17`, `sub-K2`, `sub-K21`, `sub-K22`, `sub-K29`, `sub-K32`, `sub-K35`,
  `sub-K36`, `sub-K38`, `sub-K43`, `sub-K44`, `sub-K48`, `sub-K55`, `sub-K58`,
  `sub-K59`, `sub-K61`, `sub-K64`, `sub-K68`, `sub-K69`, `sub-K76`, `sub-K78`,
  `sub-K84`, `sub-K88`, `sub-K94`, and `sub-K99`.
- ESN scaling is MaxAbs per input channel, fitted only on the selected training
  timesteps. State is reset between recordings. Training uses one-hot targets
  at each timestep; prediction averages output scores after three warmup frames,
  then takes the highest-scoring class. These scores are not calibrated
  probabilities. There is one final class decision per segment.
- The native main-branch training helper uses two terminal Ridge fitting passes.
  The CeTI adapters also reset NVAR delay history and IPReservoir internal state
  between recordings.
- Completed test evaluations use all 915 test segments at the specified
  representation. Predictions are not upsampled to manufacture additional
  decisions or to claim equivalence to the paper's 100-frame representation.

The initial 200-segment training subset is 7.16% of the training-subject pool,
5.32% of all non-test segments, and 4.28% of the entire dataset. Its 4,000 rows
also reflect using 20 frames per segment; a row comparison with the paper's
100-frame representation mixes temporal resolution with number of recordings.

Local runs used native Windows Python 3.11.9 in `envs/main`, NumPy/SciPy and
ReservoirPy 0.3.13.post1, with the main branch's pinned requirements. The project
was originally developed with Python 3.9; the native environment created for
these checks was 3.11.9. No JAX or WSL backend was used. Runtime measurements
below are local measurements; the other PC can have different timings.

## 1. Initial runtime feasibility pilots

**Question:** can native main-branch ESNs fit this representation within the
roughly 30-60 second model-training budgets used in previous experiments?

Script: ceti_esn_timing.py (`experiments/ceti_esn_timing.py`, removed).

Both pilots used 40 training segments/class (200 total, 4,000 rows) and 10
validation segments/class (50 total, 1,000 rows), at 20 frames. They compared
all 102 inputs with `leg6`. No test motion contents were read.

The first pilot (`results/ceti_timing/first_pilot/report.json`, removed) ran one seed
with one worker and a 20-second complete-trial timeout: 15 successful trials
and one preflight skip. The
stress pilot (`results/ceti_timing/stress_pilot/report.json`, removed) used four workers
and a 30-second timeout: 11 successful trials and one preflight skip.

Selected full-input results:

| Profile | Workers in batch | Fit time (s) | Complete evaluation (s) | Small-validation macro-F1 |
|---|---:|---:|---:|---:|
| Reservoir 128 + Ridge | 1 | 0.70 | 0.77 | 0.7816 |
| Reservoir 512 + Ridge | 1 | 1.12 | 1.20 | 0.7812 |
| Reservoir 1500 + Ridge | 1 | 5.07 | 5.31 | 0.7428 |
| IPReservoir 1500 + Ridge | 4 | 11.19 | 11.51 | 0.7066 |
| Reservoir 2000 + Ridge | 4 | 18.39 | 18.89 | 0.7146 |
| Reservoir 400 + RLS | 4 | 9.98 | 10.09 | 0.8061 |

Complete evaluation includes construction, fitting, a fitted-model copy, and
validation; it excludes some process startup/loading overhead. These are
single-seed sanity checks on a small validation set, not final comparisons.

Reducing inputs from 102 to six gave modest speed savings for these reservoir
profiles and generally poorer validation F1. Full-input NVAR configurations
were rejected by existing preflight memory limits before allocation. Across
the two pilots there were 26 successful trials and two preflight skips.

A separate timeout check (`results/ceti_timing/timeout_check/report.json`, removed)
used a 0.1-second trial budget and terminated as expected. It was a control-flow
check, not a model-performance measurement.

**Decision:** proceed with a small training subset and fixed-model evaluation
on the complete test holdout. Main-branch models were feasible without switching
to JAX or removing all expensive node types.

## 2. Fixed-model feasibility test on the complete holdout

Script: ceti_esn_test.py (`experiments/ceti_esn_test.py`, removed).
Artifacts: summary (`results/ceti_test/first_full_holdout/summary.txt`, removed),
report (`results/ceti_test/first_full_holdout/report.json`, removed), and
plan (`results/ceti_test/first_full_holdout/plan.json`, removed).

Two profiles, five initializations each, were trained on the same 200 segments
with all 102 inputs. All 915 test segments were evaluated at 20 frames.
There was no architecture search; all ten prescribed models completed and
were reported, without choosing the highest test score.

| Profile | Test macro-F1 | Test accuracy | Mean fit time (s) | Mean test inference (s) |
|---|---:|---:|---:|---:|
| Reservoir 2000 + Ridge | 0.7000 +/- 0.0360 | 67.91% +/- 3.63 percentage points | 14.47 +/- 1.77 | 9.47 |
| IPReservoir 1500 + Ridge | 0.6712 +/- 0.0152 | 64.50% +/- 1.60 percentage points | 11.17 +/- 0.73 | 6.85 |

The majority-class baseline had 24.81% accuracy but only 0.0795 macro-F1;
uniform-random expected accuracy and balanced accuracy are 20%. Accuracy
baselines must not be substituted for macro-F1 baselines.

**Finding:** fixed ESNs showed useful competence from a very small training
subset. This justified investigating optimization, but did not show that ESNAS
would improve on a fixed reservoir or match the paper.

## 3. Original ESNAS: five complete searches

**Evidence: user-reported results from the experiment PC.** Complete remote
reports were not supplied locally; exact architectures, runtimes, overrides,
and all validation scores are unavailable.

The script at this stage defaulted to 4,000 training rows, 50 validation
segments, 20 frames, 20 workers, population 20, 10 generations, three BO
iterations after the default probe, and three initializations per candidate.
Candidate evaluation selected its **best initialization** by validation F1.
`--repeats 5` ran five complete independent searches, not five fits of one model.

Reported test macro-F1 scores, rounded by the user:

| Search repeat (zero-based) | Approximate test macro-F1 |
|---:|---:|
| 0 | 0.73 |
| 1 | 0.68 |
| 2 | 0.72 |
| 3 | 0.74 |
| 4 | 0.71 |

The approximate mean is **0.716**, with sample SD approximately 0.023 calculated
from those rounded values. This is not an exact aggregate from raw reports.

The final-repeat screenshot gave more precise values:

- Validation macro-F1: 0.8828.
- Test macro-F1: 0.70550533.
- Test accuracy: 0.68306011.
- Test balanced accuracy: 0.69971379.

The user reported high validation F1 for most repeats. The average test result
was only modestly above the fixed Reservoir + Ridge pilot; the optimization
cost had not produced a convincing improvement.

**Interpretation:** 50 validation segments plus selection of the luckiest
initialization could produce optimistic selection scores. Subject differences
could also explain part of the gap. The validation-test gap alone did not
establish the cause or prove overfitting.

## 4. Revised ESNAS: larger validation set and seed averaging

**Changes:** keep training at 200 segments, use every segment from the ten
validation subjects (964 segments, 19,280 timestep rows), and default to one
complete search. Score a candidate by mean validation loss across three fixed
initializations; all must succeed. Save the first predetermined initialization
of the winning architecture rather than selecting its best-scoring seed.
Reports distinguish mean selection F1 from the saved model's validation F1,
and include validation scores by subject.

**User-reported outcome:** test macro-F1 **0.682**. No raw remote report or
new validation score was provided, so the full effective configuration and
validation-test gap cannot be reconstructed here.

**Finding:** this run did not improve on the original ESNAS results or the
fixed Reservoir + Ridge pilot. Increasing validation data reduced a source
of selection noise, but added no training information and did not guarantee
better test performance. No clear search benefit had been demonstrated.

## 5. SVM controls at 20 frames

Script: [svm_ceti.py](../experiments/svm_ceti.py).
Implementation: [svm.py](svm.py).

The implementation preserves the supplied pipeline:
`MaxAbsScaler -> PCA() -> SVC(probability=True)`, with RBF kernel and default
SVC hyperparameters. It uses stratified ten-fold CV **by segment**, scores
balanced accuracy, and retains the highest-scoring fold's fitted estimator
without a final refit. Scaling and PCA are fitted inside each fold.

### Full development cohort

```powershell
python experiments/svm_ceti.py --training-subset full --frames 20
```

The original run used `--frames 20` while full-cohort mode was the default.
The explicit command above reproduces that choice after the default change.
It uses all 3,757 segments from the 40 non-test subjects as the CV pool, including
the ten subjects used as separate validation subjects by ESNAS. Each fold fits
approximately 90% of that pool. The selected fold estimator evaluates all
915 held-out test segments.

**User-reported test macro-F1: approximately 0.85.** Raw report and runtime
were not collected locally.

For reference, the paper reports **0.85 F1 and 84% accuracy** for five-class
action recognition using its 100-frame representation; see
[Table 2, page 7](https://h2t.iar.kit.edu/pdf/Hanisch2024a.pdf#page=7).
Our result uses our own saved test subjects, so it is comparable performance
on the task, not recovery of the paper's exact split or full protocol.

**Finding:** 20 frames can retain enough information for an SVM to reach about
0.85 on our holdout. Temporal downsampling alone cannot explain the ESNAS score.

### Small training pool

```powershell
python experiments/svm_ceti.py --frames 20 --training-subset small --train-per-class 40
```

Uses the same original 200-segment pool sampled from the 30 training subjects.
Ten-fold CV means each individual estimator fits 180 segments and validates
on 20; it is not literally fitted on all 200 segments. Its folds are not
subject-disjoint, unlike ESNAS's separate validation subject group.

**User-reported test macro-F1: approximately 0.74.** Raw report and runtime
were not collected locally.

**Finding:** reducing the SVM development pool substantially reduced its test
score, supporting the hypothesis that training-data volume matters. The
small-data SVM still exceeded the revised ESNAS result by approximately 0.058
and the original ESNAS mean by approximately 0.024. Training amount,
validation procedure, and model representation remain distinct factors.

## 6. Fixed-ESN validation learning curve

**Question:** does adding training data help a fixed ESN, and is its fitting
time practical before paying for another complete ESNAS search?

Script: ceti_esn_learning_curve.py (`experiments/ceti_esn_learning_curve.py`, removed).

```powershell
python experiments/ceti_esn_learning_curve.py
```

Artifacts: summary (`results/ceti_learning_curve/first_validation_curve/summary.txt`, removed),
report (`results/ceti_learning_curve/first_validation_curve/report.json`, removed),
trial CSV (`results/ceti_learning_curve/first_validation_curve/trials.csv`, removed),
and configuration (`results/ceti_learning_curve/first_validation_curve/config.json`, removed).

### Design

- Fixed Reservoir 2000 + Ridge: spectral radius 0.9, leak rate 0.5,
  input connectivity 0.2, recurrent connectivity 0.1, and Ridge parameter 1e-5.
- All 102 inputs, 20 frames/segment, three-frame warmup, two Ridge passes.
- Training sizes of 40, 100, and 200 segments/class: 200, 500, and 1,000
  segments, or 4,000, 10,000, and 20,000 timestep rows.
- Nested subsets: retain earlier recordings and append class-balanced,
  subject-spread additions. The smallest subset exactly matches the original
  pilot's training records. Every size uses the same three reservoir seeds:
  `1234123123`, `1234123124`, and `1234123125`.
- Training-only scaling is refitted at each size. Every model evaluates the
  same full 964-segment validation set. **Test motion contents are not read.**
- One worker, to reduce timing contention. Complete-trial timeout: 180 seconds;
  overall trial-batch budget: 1,200 seconds. Estimated memory allowance: 2,048 MiB.
- No architecture search, hyperparameter optimization, or best-seed selection.

### Aggregate results

| Training segments/class | Training rows | Validation macro-F1 | Fit time (s) | Complete evaluation (s) | Estimated memory (MiB) |
|---:|---:|---:|---:|---:|---:|
| 40 | 4,000 | 0.7700 +/- 0.0124 | 9.37 +/- 1.85 | 15.84 +/- 1.95 | 320.8 |
| 100 | 10,000 | 0.8187 +/- 0.0090 | 21.74 +/- 2.16 | 28.37 +/- 2.38 | 705.7 |
| 200 | 20,000 | 0.8492 +/- 0.0035 | 40.20 +/- 3.37 | 46.76 +/- 3.62 | 1,347.1 |

Validation inference averaged 6.5-6.6 seconds per model. All nine trials
succeeded; every fit completed within 60 seconds. Total wall time, including
preparation and process overhead, was **288.4 seconds**.

### Individual validation results

| Reservoir seed | 4,000 rows | 10,000 rows | 20,000 rows |
|---:|---:|---:|---:|
| 1234123123 | 0.756857 | 0.822599 | 0.845247 |
| 1234123124 | 0.781456 | 0.825140 | 0.851647 |
| 1234123125 | 0.771561 | 0.808422 | 0.850764 |

**Finding:** every paired seed improved at each larger size. Mean validation
macro-F1 increased by 0.0488 at 10,000 rows and by 0.0793 at 20,000 rows,
relative to 4,000 rows. This supports increasing training data for this fixed
profile on this validation split. It does **not** establish 0.85 test F1 or
prove that an architecture search will improve on the fixed model.

**Practical consequence:** 10,000 rows provided a useful gain with roughly
22-second fits and remained under ESNAS's current 756 MiB estimated-memory
limit for this profile. The 20,000-row profile required about 1,347 MiB under
the existing estimator; it would be rejected by the current search limit.
Memory estimates are not measured peak RAM. Single-worker timings do not
predict timings or total memory with 20 concurrent workers.

## 7. ESNAS with 10,000 training rows: reported macro-F1 0.79

Following the learning curve, defaults in
[esnas_ceti.py](../experiments/esnas_ceti.py) and its data loader were updated:

| Setting | Script defaults provided for this run |
|---|---|
| Training | 100 segments/class; 500 total; 10,000 timestep rows |
| Validation | All 964 segments from the ten validation subjects; 19,280 rows |
| Frames / input channels / output classes | 20 / 102 / 5 |
| Workers | 20, intended for the experiment PC |
| Complete independent searches | 1 |
| Initializations per candidate | 3, mean validation loss; all must succeed |
| Saved initialization | First predetermined seed of winning architecture |
| Generations / population | 10 / 20 |
| BO random initial points / iterations | 0 / 3, plus the default probe |
| Initial intermediate-node count | 1-2 |
| Warmup / terminal Ridge passes | 3 / 2 |
| Time budget / estimated-memory limit | 60 seconds per nominal initialization / 756 MiB |

The timeout is combined across each BO worker's requested initializations
and probes; it is not a separate hard timer around each fit. Architecture
validity checks and memory limits still apply to all native main-branch node types.

The ESNAS loader's ordinary 100-per-class sample is generated directly at that
size. The learning curve uses nested additions from the original 40-per-class
sample. These have the same size and subject pool, but need not contain the
same recordings; the learning-curve F1 is not a prediction for the new search.

Data-only preparation confirmed `(10000, 102)` training inputs and
`(19280, 102)` validation inputs, one repeat, and 20 configured workers.
No models or search populations were constructed by this check, and test
motion contents remained unread. Artifacts:
configuration (`results/esnas_ceti/ten_thousand_rows_prepare/config.json`, removed)
and data manifest (`results/esnas_ceti/ten_thousand_rows_prepare/data.json`, removed).

Run on the experiment PC:

```powershell
python experiments/esnas_ceti.py --bo-iter 3 --repeats 1 --feature-set all
```

The explicit flags preserve this historical search budget after the later
default change described in entry 9.

**User-reported outcome:** the new ESNAS experiment achieved macro-F1 **0.79**,
reported in the context of the test comparison. Its full remote report,
validation score, selected architecture, runtime, and effective configuration
have not been collected locally. The settings above describe the script
provided for this run, rather than independently verified remote overrides.
No full 20-worker ESNAS search was launched on the local PC.

This is approximately 0.108 above the preceding 4,000-row run (0.682), 0.074
above the original five-search mean (approximately 0.716), and 0.06 below the
full-cohort SVM result (approximately 0.85). These are exploratory comparisons
across runs, not paired estimates of a causal improvement.

**Finding:** the larger-training ESNAS run is more promising. However, it uses
more recordings than the earlier 200-segment SVM and fixed-ESN test experiments.
The fixed-ESN learning curve at 500 segments measured validation, not test F1.
The matched-pool SVM comparison is now recorded in entry 8; a fixed-ESN test
comparison using the same 500 training recordings remains outstanding. These
controls help separate the benefit of architecture search from the benefit of
more data. One search also does not establish variability across search seeds.

## 8. Matched 500-segment SVM: test macro-F1 0.813951

After clarification, only the SVM experiment was changed for the next run;
ESNAS already uses 500 training segments and remains at that size. SVM script
and loader defaults are now `--frames 20 --training-subset small
--train-per-class 100`. Both use the same subject split, sampling rule and seed.

```powershell
python experiments/svm_ceti.py
```

The SVM receives 500 rows of 2,040 flattened features, representing the same
10,000 timestep rows used by ESNAS. It keeps the supplied SVM pipeline and
best-fold selection: ten-fold CV trains 450 segments per fold and retains the
selected fold model without refitting. This matches the available recording
pool, but not the exact fitted sample count or validation procedure of ESNAS.
Reports now include `selected_model_fit_segments` to make that difference
explicit. Test evaluation still uses all 915 held-out segments.

To rerun the earlier controls with the new defaults:

```powershell
# Full non-test cohort, matching the reported approximately 0.85 result:
python experiments/svm_ceti.py --training-subset full --frames 20

# Earlier 200-segment pool, matching the reported approximately 0.74 result:
python experiments/svm_ceti.py --training-subset small --train-per-class 40 --frames 20
```

Local data-only preparation (`results/svm_ceti/matched_500_prepare/data.json`, removed)
confirmed `(500, 2040)` SVM inputs; its training records exactly matched the
saved 10,000-row ESNAS preparation manifest, and test contents remained unread.

**User-provided result, 2026-10-30:** a console screenshot from the experiment
PC confirms 500 input segments, 2,040 features, 20 frames per segment, and
evaluation on all 915 held-out test segments. The selected fold was **6**
(one-based console numbering).

| Metric | Reported value |
|---|---:|
| Selected-fold validation balanced accuracy | 0.9200 |
| Test accuracy | 0.8010928961748633 |
| Test balanced accuracy | 0.814394675552499 |
| Test macro-F1 | **0.8139508398439534** |

The validation score is balanced accuracy on the selected CV fold, not
macro-F1 on ESNAS's 964-segment validation set. It must not be compared
directly with ESNAS's validation F1.

The screenshot identifies the remote results directory as
`C:\Users\admin\Desktop\ESN_research\results\svm_ceti\20261030_050631_389745`.
Its raw `config.json`, `report.json`, and predictions have not been copied
into this workspace; exact metrics above were transcribed from the console.
Matching of the remote recording IDs still depends on the shared configuration;
the local preparation check alone does not verify the remote manifest.

**Finding:** the SVM's test macro-F1 is approximately **0.024 higher** than the
reported ESNAS score of 0.79, at the same configured 500-segment pool size and
20-frame representation. This is a close exploratory comparison, but there
is no demonstrated ESNAS advantage yet. The SVM retains a 450-segment fold
estimator; ESNAS fits all 500 segments and uses a separate subject-disjoint
validation cohort. The stronger-BO, five-search ESNAS experiment in entry 9
is recorded in entry 9 with a subsequently verified mean test F1 of
0.797127 across five repeats, approximately 0.016824 below the SVM.

## 9. Increased BO budget and five independent searches: mean F1 0.797127

Following the 0.79 result, the requested next ESNAS experiment increases BO
iterations from **3 to 6** and complete independent searches from **1 to 5**.
These are now the defaults in [esnas_ceti.py](../experiments/esnas_ceti.py).

```powershell
python experiments/esnas_ceti.py --feature-set all

# Equivalent explicit search-budget settings:
python experiments/esnas_ceti.py --bo-iter 6 --repeats 5 --feature-set all
```

Training remains 100 segments/class (500 segments; 10,000 timestep rows), with
20 frames, all 102 inputs, all 964 validation segments, the same test subject
split, 20 workers, population 20, 10 generations, and three initializations per
candidate. Initialization losses are still averaged, and the first prescribed
initialization of the winning architecture is saved. The nominal per-fit time
budget and estimated-memory limit remain 60 seconds and 756 MiB.

BO still uses zero random initial points. Including the default probe, each
architecture gets seven BO evaluations instead of four. Five searches therefore
use **8.75 times the nominal model-fit budget** of the earlier single search;
this is a budget ratio, not a measured runtime prediction. Worker deadlines
automatically scale to `60 * 3 * 7 = 1260` seconds across each worker's requested
initializations and BO evaluations. The five searches use seeds `1234123123`,
`1234124123`, `1234125123`, `1234126123`, and `1234127123`; training/validation
recordings are shared across repeats.

The expanded setup was configured for the experiment PC; no full search was
launched locally.
Data-only preparation verified the new defaults and preserved the existing
training and validation recordings:
configuration (`results/esnas_ceti/bo6_five_repeats_prepare/config.json`, removed) and
data manifest (`results/esnas_ceti/bo6_five_repeats_prepare/data.json`, removed).
The historical 0.79 result remains a single-search result at three BO iterations.

**User-reported outcome, 2026-11-02:** the user completed the five repeats and
reported that test macro-F1 was still approximately **0.79**, then explicitly
confirmed that this is the **mean across all five repeats**. The user then
supplied the complete five-repeat report as text, giving exact metrics,
architectures, and timings below. The remote `config.json`, prediction files,
and a failure-cause breakdown have not been supplied.

An initially pasted two-entry report was not the complete result: its test
scores were 0.786849 and 0.799326, with mean 0.793088. Those entries also had
different architectures and timings from repeats 0 and 1 in the later full
report. They must not be appended to or averaged with the five-repeat result.
The latest complete report is used as the authoritative result for this entry.

### Complete five-repeat results

| Repeat | Selection mean validation F1 | Saved-model validation F1 | Test macro-F1 | Search time (hours) | Recorded candidate slots |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.848561 | 0.858711 | 0.804954 | 3.9834 | 1,673 |
| 1 | 0.841365 | 0.861678 | 0.801037 | 2.7911 | 1,540 |
| 2 | 0.852329 | 0.842490 | 0.802643 | 3.0327 | 1,540 |
| 3 | 0.845873 | 0.851531 | 0.796461 | 4.0036 | 1,673 |
| 4 | 0.835624 | 0.808213 | 0.780541 | 4.0772 | 1,673 |

- Mean test macro-F1: **0.7971269087489243**, as reported in the JSON.
- Sample SD of test macro-F1 across the five repeats: **0.0097790943**.
- Test macro-F1 range: **0.780541-0.804954**.
- Mean test accuracy: **0.787103825136612**.
- Mean saved-model validation macro-F1: **0.8445247890**.
- Mean selection score across repeats: **0.8447504289**. This score already
  averages three initializations within each architecture evaluation.
- Mean saved-model validation minus test F1: **0.0473978803**.
- Total reported search time: **64,396.9493 seconds = 17.8880 hours**;
  mean 3.5776 hours per search. These are `search_seconds` totals, not an
  end-to-end timing including all data preparation and test inference.
- Total recorded candidate slots: **8,099**. The count includes failures and
  timeout placeholders; it is not 8,099 successful trained models or unique
  architectures. The three initializations per candidate are another dimension.

The script rewrites the aggregate `report.json` after every completed repeat,
so an intermediate file can contain fewer than five entries. Repeats 0 through
4 are **five** repeats, despite the final index being 4.

### Winning architectures

All include a 102-channel Input and five-class readout; consecutive nodes
are connected in a chain.

| Repeat | Architecture | Selected parameters |
|---:|---|---|
| 0 | Reservoir 328 -> Ridge | leak 0.683591; spectral radius 0.5; input connectivity 0.05; recurrent connectivity 0.5; Ridge 0 |
| 1 | NVAR -> Reservoir 1295 -> Ridge | NVAR delay 4/order 1/stride 2; reservoir leak 0.945605, spectral radius 1.361423, input connectivity 0.293943, recurrent connectivity 0.299284; Ridge 0 |
| 2 | Reservoir 470 -> Ridge -> Ridge | leak 0.438162; spectral radius 0.727796; input connectivity 0.061198; recurrent connectivity 0.304763; Ridge parameters 1.506716e-5 and 9.816221e-5 |
| 3 | Reservoir 611 -> Ridge | leak 0.580122; spectral radius 0.611953; input connectivity 0.091108; recurrent connectivity 0.433063; Ridge 7.018722e-5 |
| 4 | Reservoir 423 -> Ridge | leak 0.656772; spectral radius 1.247442; input connectivity 0.079126; recurrent connectivity 0.091159; Ridge 1.529146e-5 |

These are different winners across repeats; the search is not returning one
identical architecture every time. The two consecutive Ridge nodes in repeat 2
do not introduce an additional nonlinear feature transformation. The NVAR in
repeat 1 has order 1, so it adds linear delayed features before the nonlinear
reservoir. The zero Ridge parameters in repeats 0 and 1 mean those selected
readouts have no Ridge penalty; they are not evidence of a failed fit by themselves.

### Validation subject differences

Validation subject `sub-K49` had macro-F1 values 0.662606, 0.614519, 0.510345,
0.511628, and 0.512941 (mean **0.562408**). Subject `sub-K14` was consistently
around 0.72-0.74, while some other validation subject scores approached 1.0.
This shows substantial variation among unseen subjects. It does not establish
that any subject's data is faulty or identify which test subjects are difficult.
Per-class and per-subject test predictions are needed for that diagnosis.

### Terminal failure and timeout evidence

The supplied terminal excerpt shows repeated generation evaluation times of
approximately **1,266-1,277 seconds**, near the configured **1,260-second** BO
worker-batch deadline. Generation 6 includes a stagnation-triggered random
population and takes approximately **2,541 seconds**, consistent with two
such batch evaluations plus overhead. The displayed best fitness
`0.164375637949159` corresponds to validation F1 `0.835624362050841`, exactly
matching repeat 4's final selection score.

Reported generation failure rates were **19.29%, 55.71%, 31.43%, 61.43%,
45.71%, and 86.43%**. These are not measured timeout rates:

- [generationRun](../src/algorithms/ESN_GA_BO.py) counts recorded losses equal
  to the default failure loss of 1.0 in its recent fitness window.
- [CetiESNAS](search.py) maps an unfinished/failed BO job to seven failed
  candidate slots. Any completed initialization exception also returns the
  default failure loss, without recording its exception details.
- BO validity rejections, including memory/readout constraints, produce the
  same default loss. Even a valid zero-F1 model could share that loss value.
- Consequently, the displayed percentage mixes causes and counts candidate
  slots, not necessarily distinct failed models or BO jobs. A reset generation's
  recent window is also not a clean summary of all work done in that generation.

Code inspection found that [BO](../src/algorithms/ESN_GA_BO.py) returns results
only after its complete search finishes. The
[pool runner](../src/parallel_processing.py) applies a common batch deadline,
returns `None` for jobs unfinished when collected, and terminates the pool on
context exit. Successful earlier BO points from an unfinished job are therefore
not retained in the parent search. The repeated near-deadline timings strongly
suggest timeout-limited batches, but the supplied logs do not establish how
many failures were timeouts versus other causes.

**Finding:** the SVM's 0.813951 is **0.016824** above the five-repeat ESNAS
mean; it is **0.008997** above the best observed ESNAS repeat. The best repeat
is descriptive, not a model-selection rule based on test scores. More BO did
not demonstrate a clear observed gain over the earlier approximate 0.79,
but high failure rates and loss of partial BO results mean this experiment
does not establish that a well-executed larger search cannot help.

Before further increasing BO, the next implementation priorities are to log
failure causes and completed-work counts, and preserve successful BO points
when a later point exceeds the deadline. A small controlled timing comparison
at fewer workers could test CPU/RAM contention; 20-worker contention is a
hypothesis, not confirmed by the supplied report. A fixed-ESN test control at
the same 500-segment pool remains outstanding.

## 10. ESNAS with 3-4 intermediate nodes, five searches

**Evidence:** complete user-reported terminal output from
`C:\Users\admin\Desktop\ESN_research\results\esnas_ceti\20261103_214252_918257`.
The remote JSON report and winning architectures have not been inspected.

The configured initial intermediate-node range increased from 1-2 to 3-4.
Training remained 500 segments at 20 frames per segment (10,000 rows), with
all 102 inputs. Validation used 964 segments (19,280 rows); the established
test split contains 915 segments. Other search settings remained 10 generations,
population 20, six BO iterations plus the default point, three initializations
per candidate, five repeats, and 20 workers.

| Repeat | Selection mean validation F1 (rounded) | Saved-model validation F1 (rounded) | Test macro-F1 |
|---:|---:|---:|---:|
| 0 | 0.8499 | 0.8420 | 0.777827 |
| 1 | 0.8418 | 0.8379 | 0.789627 |
| 2 | 0.8413 | 0.8471 | 0.794247 |
| 3 | 0.8372 | 0.8256 | 0.804507 |
| 4 | 0.8402 | 0.8140 | 0.797762 |

Mean test macro-F1 from the full-precision console values is
**0.7927939394**, with sample SD **0.0099752050**. This is 0.004333 below
the earlier 1-2-node mean (0.797127), and 0.021157 below the 500-segment
SVM result (0.813951). The small decrease alone does not establish a
systematic disadvantage for larger architectures.

The execution evidence is more concerning: repeat 4 generations 4, 5, 6,
9, and 10 each reported all 20 BO jobs timing out and 100% failure. Each
such batch used approximately 21 minutes without returning candidate results.
The 1,260-second deadline is 60 seconds times three initializations times
seven BO points; it is enforced on whole BO jobs through a common batch
deadline, rather than independently on each model fit. Successful earlier
points within an unfinished job are discarded by the current implementation.

Other generations had substantial failures without timeout warnings, so
timeouts cannot explain every failure. Validity rejections and evaluation
exceptions still share the same default loss. CPU/RAM contention at 20
workers remains a hypothesis requiring measurement.

**Finding:** increasing architecture complexity did not improve observed
test performance under this execution budget. Before another large search,
preserve completed BO evaluations across later timeouts, record failure
causes, and check runtime at a few worker counts. These logs do not establish
that larger models have intrinsically worse predictive capacity. No search
code or parameters were changed in response to this report.

## Implementation checks, separate from scientific results

| Check | Outcome | Artifacts |
|---|---|---|
| SVM 20-frame smoke run: 20 training segments, two folds | Completed; test macro-F1 0.5207 | Report (`results/svm_ceti/smoke_20/report.json`, removed) |
| SVM 100-frame smoke run: 20 training segments, two folds | Completed; test macro-F1 0.5181 | Report (`results/svm_ceti/smoke_100/report.json`, removed) |
| Original ESNAS smoke: four tiny seed architectures, two workers, one generation | Completed; eight candidate evaluations, validation F1 0.5743, test F1 0.6367 | Report (`results/esnas_ceti/smoke_check/report.json`, removed) |
| Revised-evaluator ESNAS smoke, same bounded setup and 50-segment validation cap | Completed; same validation/test F1; mean and saved-model metrics recorded separately | Report (`results/esnas_ceti/expanded_validation_smoke/report.json`, removed) |
| Full-validation preparation | Confirmed 4,000 train / 19,280 validation rows | Configuration (`results/esnas_ceti/expanded_validation_prepare/config.json`, removed) |
| Updated 10,000-row preparation | Confirmed 10,000 train / 19,280 validation rows | Configuration (`results/esnas_ceti/ten_thousand_rows_prepare/config.json`, removed) |
| Automated CeTI tests after learning-curve addition and default-size change | 29 passed | Experiment tests (`tests/test_ceti_experiments.py`, removed), data/model tests (`tests/test_ceti_timing.py`, removed), learning-curve tests (`tests/test_ceti_learning_curve.py`, removed) |

Smoke scores verify execution and reporting. They are not tuned baselines and
must not be confused with full SVM runs. At the time of these implementation
checks, only a 100-frame smoke check had been recorded. A later matched
100-frame SVM run is summarized below.

Tests cover interpolation and SVM parity with supplied code, training-only
scaling, subject separation and test-file access guards, sequence reset and
pickling, mean-initialization selection, nested balanced subsets, and paired
learning-curve summaries. The latest checks passed on Python 3.11.9; this does
not establish Python 3.9 compatibility.

## Conclusions and outstanding evidence

1. Native main-branch ESNs are computationally feasible at the tested sizes;
   the fixed profile's fit cost increased from about 9 to 40 seconds as rows
   increased from 4,000 to 20,000 with one worker.
2. ESNAS has not demonstrated a clear advantage over fixed ESNs or the SVM
   under the original small-training setup. Larger validation alone did not
   produce a better reported test score.
3. More training data helped both the reported SVM test comparison and the
   fixed-ESN validation curve. Different validation procedures, representations,
   and subject cohorts prevent attributing the entire gap to data size alone.
4. The 10,000-row search now has a user-reported test macro-F1 of 0.79.
   The SVM comparison at the same configured 500-segment pool size achieved
   test macro-F1 0.813951. The complete six-BO-iteration, five-search report
   gives **0.797127 +/- 0.009779**, approximately 0.016824 below that SVM,
   at 17.89 reported search hours. The near-deadline generation times and
   high mixed-cause failure rates require investigation before more BO.
   A fixed-ESN test comparison at that size also remains outstanding. Repeated use
   of this test holdout for development means these scores are exploratory,
   rather than a fresh untouched final evaluation.
5. Collect the remote SVM and ESNAS `config.json`, `report.json`, and prediction
   files to replace approximate numbers and verify exact settings. Local
   artifact links depend on keeping the corresponding `results/` directories;
   those local run outputs were removed when the investigation was paused.

## 11. Handcrafted searches and 100-frame replay

Two separate, validation-guided searches each tested 100 ESN architectures at
20 frames per segment. The simple search refined Reservoir dynamics, widths,
readouts, NVAR and IP variants. The complex search explored parallel and deep
reservoirs, skip connections and mixed branches. In each search, five batches
of 20 were designed in sequence: validation scores, fit times and failures from
one batch informed the next. The top ten were selected by validation macro-F1
before being evaluated on all 915 test segments. One initialization seed was
used per candidate. The simple search had 99 finite fits; the complex search
had 100. Their detailed batch decisions and ranked test scores are in the
separate handcrafted-search documents linked above.

The 100-frame runs replayed those *same frozen candidate lists*, ranked them
again using 100-frame validation scores, then tested their new top tens. They
were not a second guided architecture search. All runs used the same 500
training segments, 964 validation segments, ten test subjects, and 102 input
channels; 100 frames added no independent recordings. The 100-frame ESN
warmup was 15 frames, preserving the 15% fraction used at 20 frames.

| Method | Frames/segment | Validation-selected test macro-F1 | Top-ten mean test macro-F1 |
|---|---:|---:|---:|
| Simple ESN | 20 | 0.807317 | 0.809114 |
| Complex ESN | 20 | 0.800140 | 0.799868 |
| Simple ESN | 100 | 0.749872 | 0.792753 |
| Complex ESN | 100 | 0.806423 | 0.809280 |
| Paper-style SVM, matched 500-segment pool | 20 | 0.813951 | N/A |
| Paper-style SVM, matched 500-segment pool | 100 | 0.800587 | N/A |

The 100-frame complex validation winner scored 0.873925 on validation and
0.806423 on test, a 0.067502 gap. The 100-frame simple winner scored
0.856001 and 0.749872 respectively, a 0.106129 gap. The complex top-ten mean
test score rose from 0.799868 at 20 frames to 0.809280 at 100 frames, while
the matched SVM dropped from 0.813951 to 0.800587. Median ESN fit time rose
3.8-fold for simple models and 4.3-fold for complex models. These results do
not establish a dataset-wide performance ceiling; the 500-recording training
limit and repeated exploratory use of the holdout constrain the inference.
