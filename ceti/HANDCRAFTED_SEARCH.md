# Handcrafted CeTI ESN search

Archived findings: the run outputs and one-off manual-search script were
removed when the investigation was paused on 2026-11-19. Artifact paths and
commands below record the original workflow and are no longer runnable as-is.

This is a separate diagnostic from the ESNAS experiments in
`EXPERIMENT_LOG.md`. Run completed 2026-11-09. Its question is whether informed architecture choices
can find a stronger ESN with the same limited training sample, and whether
validation ranking transfers to the held-out subjects.

The search uses the existing subject-disjoint split: 500 balanced training
segments (10,000 frames), all 964 validation segments (19,280 frames), and
20 frames per segment with all 102 input channels. The test subjects and
preprocessing match `experiments/esnas_ceti.py`. One fixed initialization
seed per candidate makes architecture comparisons reproducible; this does
not measure seed variability. Each model is trained once, scored on all
validation segments, and saved. Only after the candidate set is complete
will validation macro-F1 select the ten saved models for test evaluation.
The first-ranked validation model is the primary comparison; the best test
score among ten is descriptive, not a selection rule.

The starting batch of 20 was chosen from the previous ESNAS winners:
single reservoirs near 328-611 units with Ridge readouts, nearby changes
to state size, leak, spectral radius and regularization, linear NVAR before
a reservoir, plus a few IP, RLS and LMS controls. I inspected validation
scores, fit times and failures after each 20-model batch before choosing the
next. Every addition to `candidates.json` has a rationale. No test recording
was read during these choices.

Run directory:
`results/ceti_manual_search/human_search_100/`. The script is
`experiments/ceti_manual_search.py`. It supports `init`, resumable
`evaluate`, `summary`, and `test`; `test` requires 100 listed candidates and freezes
the validation top ten in `selection.json` before loading the test data.
Individual models have a 180-second process deadline and each outcome is
written separately. The run directory holds the candidate manifest,
validation records, saved fitted models, and later the test report.

This is an exploratory diagnostic. We have already examined this test
holdout in earlier work, so it cannot be described as an untouched final
estimate or a strict upper bound on ESN performance.

## Handcrafted decisions

| Batch | Observation available before the batch | Choice for the next 20 models |
|---:|---|---|
| 1 | Prior ESNAS winners were mostly single Reservoir -> Ridge, 328-611 units. | Cover those winners, nearby sizes and dynamics, linear NVAR, IP, RLS and LMS. |
| 2 | The prior 328-unit model led at 0.8587 validation F1; the strongest NVAR variant reached 0.8452. | Refine the 328-unit settings and test a few NVAR and 470-unit variants. |
| 3 | A 328-unit, leak 0.55 model reached 0.8597. | Search nearby widths and dynamics, while checking deeper reservoirs, linear NVAR alone, IP and online readouts. |
| 4 | A 328-unit, leak 0.55, spectral radius 0.4 model reached 0.8662. Deeper chains were around 0.76-0.82. | Refine spectral radius, leak, width and connectivity around the simpler leader; retain a few NVAR and RLS alternatives. |
| 5 | Leak 0.65 and spectral radius 0.4 reached 0.8678; larger NVAR and RLS variations did not exceed it. | Stress the leader's dynamics, connectivity and Ridge penalty, plus two final NVAR variants. |

Spectral radius 0.4 is **outside** ESNAS's current 0.5-2.0 ordinary-reservoir
range. The final batch also tried values below 0.5 and recurrent density above
0.5. Any gain from these settings is evidence about the ESN family, but does
not show that the current ESNAS search could find that model unchanged.

## Validation and frozen test result

Exactly **100 configurations** were attempted. **99** fit and produced finite
validation scores. The 512-unit LMS model with learning rate 0.01 produced
non-finite validation scores; its failure and traceback were retained. The
remaining 99 were ranked by validation macro-F1. Ties were settled by the
order in which candidates were proposed. The top ten were written to
`selection.json` **before** any test files were loaded. All ten saved models
were then evaluated on **915 segments from the ten held-out subjects**.

| Validation rank | Model | Validation macro-F1 | Test macro-F1 |
|---:|---|---:|---:|
| 1 | `r40_leak65` | 0.867840 | **0.807317** |
| 2 | `final_ridge1e4` | 0.867840 | 0.807317 |
| 3 | `final_ridge1e3` | 0.867840 | 0.807317 |
| 4 | `final_ridge1e2` | 0.867840 | 0.807317 |
| 5 | `final_leak70` | 0.867061 | 0.806386 |
| 6 | `final_sr32` | 0.866312 | **0.816219** |
| 7 | `r55_sr40` | 0.866196 | 0.810624 |
| 8 | `r40_leak60` | 0.866083 | 0.809404 |
| 9 | `r55_sr35` | 0.865281 | 0.810870 |
| 10 | `final_leak75` | 0.865273 | 0.808368 |

The validation winner is Input(102) -> Reservoir(328 units, leak 0.65,
spectral radius 0.4, input connectivity 0.05, recurrent connectivity 0.5)
-> Ridge(5 outputs, penalty 0). Its test accuracy is **0.8000**. Its test
macro-F1 is **0.006634 below** the user-reported 500-segment SVM result
(0.813951), and **0.010190 above** the prior five-repeat, 1-2-node ESNAS
mean (0.797127). These comparisons share the configured pool size and split;
the ESNAS figure is an average across different searches while this is one
manually selected model.

The ten validation scores average **0.866757** and test scores average
**0.809114**, a **0.057643** F1 gap. The test scores are not independent:
the four leading Ridge variants made identical test predictions, leaving
**seven distinct prediction sets** among the ten. The 0.816219 test score
belongs to validation rank six and is descriptive; selecting it as the winner
would use the test set for tuning. The validation winner's weakest test
subjects were `sub-K101` (F1 0.599), `sub-K19` (0.673), `sub-K27` (0.673),
and `sub-K97` (0.676), indicating substantial subject variation.

This hand-guided search found only a modest gain over earlier ESNAS and did
not close the validation-to-test gap. The 0.4 spectral-radius result suggests
one concrete search-space change worth testing in ESNAS, but the top-ten
comparison does not establish an ESN performance ceiling. More training
segments, different features, and other model families remain unexplored in
this diagnostic.

## Artifacts and commands

- `results/ceti_manual_search/human_search_100/candidates.json`: all 100
  architectures and the rationale for each.
- `validation_summary.json`: ranking, fit times, and failed candidates.
- `selection.json`: validation-only top-ten freeze.
- `test_report.json` and `test_<model>.csv`: full test metrics and per-segment
  predictions for each selected model.
- `models/<model>.pkl`: fitted models saved before test evaluation.

From the repository root, with the native main-branch Python environment:

```powershell
envs/main/Scripts/python.exe experiments/ceti_manual_search.py init --run-dir results/ceti_manual_search/new_run
envs/main/Scripts/python.exe experiments/ceti_manual_search.py evaluate --run-dir results/ceti_manual_search/new_run
envs/main/Scripts/python.exe experiments/ceti_manual_search.py append2 --run-dir results/ceti_manual_search/new_run
envs/main/Scripts/python.exe experiments/ceti_manual_search.py evaluate --run-dir results/ceti_manual_search/new_run
# Inspect results and repeat with append3, append4 and append5.
envs/main/Scripts/python.exe experiments/ceti_manual_search.py test --run-dir results/ceti_manual_search/new_run
```

The `append*` stages encode decisions made after the preceding validation
batch in this run. For a new truly human-guided run, inspect its results and
revise those choices before appending them.
