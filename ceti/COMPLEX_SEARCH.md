# Complex CeTI ESN search

Archived findings: the run outputs and one-off manual-search scripts were
removed when the investigation was paused on 2026-11-19. Artifact paths and
commands below record the original workflow and are no longer runnable as-is.

This is a second, separate handcrafted search focused on graph structure.
Run completed 2026-11-09.
It uses the same saved subject split, 500 training segments, 964 validation
segments, 20 frames per segment, and all 102 input channels as the simpler
100-model search. The test set has 915 segments and is loaded only after
the validation top ten are frozen. Results are stored in
`results/ceti_complex_search/human_complex_100/`.

The first batch includes two- and three-branch parallel reservoirs, unequal
branch widths, branches with different leak or spectral radius, an IP plus
ordinary reservoir, direct input-to-readout skips, intermediate readout skips,
NVAR alongside a reservoir, and three-reservoir deep chains. Reservoir
outputs are concatenated at the Ridge readout by ReservoirPy's graph model.
A small independent fit verified that a two-branch model received the sum of
the branch widths at its readout. Each later 20-model batch was chosen after
reviewing the preceding validation results, before the test set was read.

The experiment runner is `experiments/ceti_manual_search.py`; the complex
graph plans are in `experiments/ceti_complex_candidates.py`. Each model uses
one fixed initialization seed, a 180-second process deadline, and its own
saved fitted model and validation record. As with the first search, this
holdout has been used for previous exploratory development and is not an
untouched final test estimate.

## Validation-guided decisions

| Batch | Prior validation evidence | Chosen direction |
|---:|---|---|
| 1 | The previous 100-model search had tested only four deep chains and no parallel graph. | Cover parallel, residual, direct-input skip, NVAR branch, IP branch and three-deep graph structures. |
| 2 | Parallel 128+256 scored 0.8577; three-deep chains scored 0.757-0.788. | Refine unequal branch widths and distinct leak/spectral radii, with a few other graph controls. |
| 3 | Radii 0.4 and 0.8 in parallel scored 0.8704, above the best simple model's 0.8678. | Refine both branches' dynamics and try adding a third branch, raw-input skip or deeper edge. |
| 4 | Raising the first branch's leak to 0.9 scored 0.8741. Third branches and deeper links were worse. | Refine leaks and radii around the two-branch leader; retain a few structural checks. |
| 5 | First-branch radius 0.5 scored 0.8804. | Test combinations of the strongest changes and branch-specific width/connectivity variations. |

All **100** architectures fit and received finite validation scores. There
were no worker timeouts. Every candidate's architecture, rationale, fit time,
and validation score is recorded in the run directory. The top ten were
frozen in `selection.json` by validation macro-F1, with earlier proposal
order breaking ties. Only then were the 915 test segments loaded.

## Frozen top-ten result

| Validation rank | Model | Validation macro-F1 | Test macro-F1 |
|---:|---|---:|---:|
| 1 | `c4_first_sr50` | **0.880437** | **0.800140** |
| 2 | `c5_first_leak95` | 0.880437 | 0.800420 |
| 3 | `c5_first_leak100` | 0.879562 | 0.800299 |
| 4 | `c5_first_sr55` | 0.878577 | 0.803414 |
| 5 | `c5_first_sr60` | 0.877704 | 0.803148 |
| 6 | `c4_second_leak75` | 0.877651 | 0.799429 |
| 7 | `c5_second_sr70` | 0.877292 | 0.795158 |
| 8 | `c4_second_sr70` | 0.877286 | 0.798814 |
| 9 | `c5_combined70_75` | 0.876281 | 0.801102 |
| 10 | `c5_second_leak75` | 0.875827 | 0.796757 |

The validation winner has two **parallel reservoirs** feeding one Ridge
readout. One branch has 128 units, leak 0.9 and spectral radius 0.5; the
other has 256 units, leak 0.65 and radius 0.8. Both use input connectivity
0.05 and recurrent connectivity 0.5. The Ridge penalty is 1e-5. Its test
accuracy is **0.785792** and test macro-F1 is **0.800140**. All its parameters
fall within the main ESNAS ordinary-reservoir ranges, although the search
currently initializes 3-4 intermediate nodes, while this graph has two.
The earlier 1-2-node setting covered its node count; search success and
the likelihood of producing this graph remain separate questions.

Across the top ten, mean validation F1 is **0.878105**, mean test F1 is
**0.799868**, and the mean gap is **0.078237**. The ten test prediction sets
are distinct. The winner's own validation-to-test gap is **0.080297**. Its
weakest test subjects were `sub-K27` (F1 0.508), `sub-K97` (0.656), `sub-K101`
(0.664), and `sub-K19` (0.673). Subject variation remains substantial.

For the primary models chosen solely by validation, this complex search
improved validation F1 over the simpler handcrafted search by **0.012596**
(0.880437 versus 0.867840), while test F1 was **0.007177 lower** (0.800140
versus 0.807317). It is also below the user-reported 500-segment SVM test
macro-F1 of 0.813951. The more complex architecture therefore did not
improve held-out performance under this training budget. The larger gap is
consistent with validation selection not transferring well across subjects;
the run does not isolate the cause or establish a performance ceiling.

## Artifacts

- `candidates.json`: 100 graph architectures and reasons for trying each.
- `validation_summary.json`: validation ranking and fit times.
- `selection.json`: frozen top ten, written before test loading.
- `test_report.json`: complete test metrics for the ten selected models.
- `test_<model>.csv`: segment-level test predictions.
- `models/<model>.pkl`: fitted models saved during validation.

To reproduce the workflow from the repository root with the main-branch
Windows Python, run `experiments/ceti_manual_search.py init --plan complex`
with a new `--run-dir`, then `evaluate`. After examining each batch, run
`append2`, `append3`, `append4`, and `append5`, each followed by `evaluate`.
Finally, run `test` to freeze the validation top ten and read the holdout.
The stage choices encode decisions made from this run; revise them after
validation for a new human-guided search.
