# CeTI 100-frame comparison

Archived findings: the run outputs and one-off manual-search scripts were
removed when the investigation was paused on 2026-11-19. Artifact paths below
record the original runs and are no longer present.

This run repeats the two earlier 100-model handcrafted searches and the
paper-style SVM with **100 interpolated frames per segment**. The 20-frame
simple and complex candidate lists are frozen and replayed unchanged. This
isolates the temporal resolution change from architecture search choices;
the 100-frame runs still rank their models using their own validation scores.

All runs use the same saved subject split and the same 500 balanced training
segments from 30 training subjects, 964 validation segments from ten different
subjects, and 915 test segments from the ten held-out subjects. ESNs have
102 inputs per frame, two Ridge fitting passes, one fixed initialization seed
per architecture, and a per-model wall-clock limit of 900 seconds. Warmup
is 15 of 100 frames, preserving the prior 15% warmup fraction (3 of 20).
The SVM flattens each segment to 10,200 inputs and follows the supplied
MaxAbsScaler -> PCA -> SVC pipeline and ten-fold segment CV. Its selected
fold estimator is fitted on 450 of the 500 training segments.

ESN test files remain unopened until each 100-frame validation ranking is
complete and the top ten are frozen. The SVM test data are loaded after its
fold selection. The same holdout has been examined in earlier exploratory
work, so these results are useful for comparison but not an untouched final
estimate.

## Matched data and completed runs

Both 100-frame ESN runs replayed all 100 candidate architectures from their
respective 20-frame runs. The candidate lists were frozen before the new
validation results. The same training and validation recording IDs, split,
and 102 input columns were verified across all four ESN runs. The matched
20- and 100-frame SVM runs use those same training recording IDs, the same
split, and the same ordered 915 test recordings. The 100-frame ESN arrays
are `(500, 100, 102)` training and `(964, 100, 102)` validation. The SVM
training matrices are `(500, 2040)` and `(500, 10200)` respectively.

| Method | Frames | Successful / attempted | Validation F1 of selected ESN | Test F1 of validation-selected model | Mean test F1 of validation top ten |
|---|---:|---:|---:|---:|---:|
| Simple ESN | 20 | 99 / 100 | 0.867840 | 0.807317 | 0.809114 |
| Simple ESN | 100 | 99 / 100 | 0.856001 | **0.749872** | 0.792753 |
| Complex ESN | 20 | 100 / 100 | 0.880437 | 0.800140 | 0.799868 |
| Complex ESN | 100 | 100 / 100 | 0.873925 | **0.806423** | 0.809280 |

The failed simple candidate was `r512_lms` at both frame counts; it produced
non-finite validation outputs. No 100-frame ESN candidate timed out.

The 100-frame simple validation winner was `r40_rc40`: one 328-unit
reservoir with leak 0.55, spectral radius 0.4, input connectivity 0.05,
recurrent connectivity 0.4, then an unpenalized Ridge readout. Its validation
F1 was 0.856001 and test F1 0.749872, a **0.106129 gap**. The other nine
selected simple models scored 0.783465-0.808081 on test. The simple top ten
averaged a 0.058068 validation-to-test gap.

The 100-frame complex winner was `c4_second_leak45`: two parallel reservoirs
with 128 units / leak 0.9 / radius 0.4 and 256 units / leak 0.45 / radius
0.8, feeding one Ridge readout. Both branches have input connectivity 0.05
and recurrent connectivity 0.5. Its validation F1 was 0.873925 and test F1
0.806423, a **0.067502 gap**. The complex top ten averaged validation
0.872614, test **0.809280**, and a **0.063335 gap**. The highest test F1
within those ten was **0.818453**, at validation rank seven; this is a
descriptive score, not the validation-selected result.

For context, the corresponding 20-frame simple and complex winners had test
F1 0.807317 and 0.800140. The 100-frame complex winner gained 0.006283
over its 20-frame counterpart, while the 100-frame simple validation winner
lost 0.057445. Selection can change with frame count, so these are
comparisons of the same *search protocol and fixed candidate lists*, not
paired predictions from an identical fitted architecture.

## SVM at 100 frames

The paper-style SVM was run with `--training-subset small
--train-per-class 100 --frames 100 --n-jobs 1`. Ten-fold CV selected fold
10 (one-indexed), with balanced accuracy **0.9200**. Its fitted model used
450 training segments and 450 PCA components. On all 915 held-out segments:

| Frames | Selected fold | Test accuracy | Test balanced accuracy | Test macro-F1 |
|---:|---:|---:|---:|---:|
| 20 | 6 | 0.801093 | 0.814395 | **0.813951** |
| 100 | 10 | 0.791257 | 0.805745 | **0.800587** |

The 20-frame control was rerun locally and exactly reproduced the earlier
reported 0.813951 F1. The 100-frame SVM was **0.013364 lower**. Its selected
CV fold changed, so this difference includes the effect of selecting a
different 450-segment fitted estimator under the same SVM procedure.
The 100-frame complex ESN validation winner was **0.005836 above** this
matched 100-frame SVM, but **0.007528 below** the 20-frame SVM control.

Median ESN fit time increased from **3.28 to 12.50 seconds** for simple
models (3.8x), and from **4.16 to 17.75 seconds** for complex models (4.3x).
The SVM's complete data-load plus CV time increased from **2.84 to 7.16
seconds** (2.5x) on this machine. These are observed timings, not a scaling
law; model families and overhead differ.

## Interpretation and artifacts

Using 100 frames added no independent training recordings. It lowered the
selected simple ESN and SVM test scores and modestly improved the selected
complex ESN score. The complex top-ten average also improved from 0.799868
to 0.809280, so extra temporal detail may help some parallel reservoirs.
The 100-frame validation-to-test gaps remain large and model selection is
unstable, especially for the simple run's first-ranked model. More frames
alone did not solve the subject-transfer problem in this controlled replay.
The experiment is exploratory because this holdout has been used repeatedly
throughout the project.

- Simple 100-frame run:
  `results/ceti_manual_search/simple_100_frames_20261109/`.
- Complex 100-frame run:
  `results/ceti_complex_search/complex_100_frames_20261109/`.
- SVM 100-frame run:
  `results/svm_ceti/matched_500_100_frames_20261109/`.
- Local SVM 20-frame control:
  `results/svm_ceti/matched_500_20_frames_local_20261109/`.

Each ESN run contains `candidates.json`, `validation_summary.json`, the
validation-only `selection.json`, `test_report.json`, per-model test
predictions, and saved fitted models. Its `config.json` records the frozen
candidate source and SHA-256 checksum. The SVM run contains its config,
data manifest, CV/test report, and segment-level predictions.
