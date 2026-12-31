# How many views are enough?

[Five-page research brief](AgroLens-study.pdf) · [Per-nut outcomes](../experiments/results/study/nut_quality_model_float32/nuts.csv) · [Code](../ml/study.py)

## Question

A bad angle may conceal a defect. If a phone can request another view or defer to an inspector, how often can it avoid accepting a damaged nut while limiting capture effort?

The reported experiment simulates an inspection with **previously captured views**. It does not measure the number of photos real users will take, their time, or their performance in Samegrelo. It excludes retakes and the app's image-quality heuristics.

## Methods

The three classes are visibly intact in-shell hazelnuts, shelled kernels and visibly damaged in-shell hazelnuts. Kernels represent processing state. Report in-shell accuracy separately on the 159 in-shell test objects. The data audit verifies 1,577 physical IDs across disjoint train, validation and test partitions. See the [dataset card](DATASET_CARD_NUT_QUALITY.md).

The archived training run used transfer learning with [MobileNetV2](https://openaccess.thecvf.com/content_cvpr_2018/html/Sandler_MobileNetV2_Inverted_Residuals_CVPR_2018_paper.html). The current app packages the original Float32 TFLite export to avoid an additional source of score drift. The larger model costs 8.49 MiB. The report distinguishes this model from fresh quantizations and frozen-backbone probes.

### Fixed budgets

Enumerate every nonempty subset of the ten views of each nut, 1,023 subsets per object. For every budget, first average the correctness indicator across subsets for a given nut, then across nuts. The six methods use raw class scores.

- Arithmetic mean of the probability vectors.
- Vote by highest-scoring class with mean probability as a tie-breaker.
- Mean log probability (same winning class as geometric pooling). Scores are clipped below at 1e-8.
- Arithmetic mean weighted by each view's maximum score.
- Flag if the maximum damage score reaches 0.5. Otherwise choose between the mean intact and kernel scores.
- The same rule using one minus the product of non-damage probabilities. This Noisy-OR score can grow with repeated correlated views.

### Sequential rule

Fit a scalar temperature by minimizing validation image negative log likelihood, following [Guo et al. (2017)](https://proceedings.mlr.press/v70/guo17a.html). Apply softmax to clipped log probabilities divided by this temperature. Decision scores are experimental. Calibration can fail on new data and actually worsened both held-out ECE and Brier score in this run.

Select from 36 combinations using 24 validation permutations per nut (seed 123). Consider minimum views of 3, 5 or 7, intact veto limits of 0.10, 0.25 or 0.40, immediate flag thresholds of 0.90 or 0.99, and confidence cutoffs of 0.75 or 0.90. Minimize the following exploratory penalty using rates in [0,1].

```text
10 × damaged accepted as intact / damaged
+ 2 × intact flagged as damaged / intact
+ manual review fraction
+ 0.015 × average photo count
+ 0.5 × (1 − unconditional accuracy)
```

These weights express a preference for fewer escapes. They do not represent measured economic costs. Review is deliberately penalized both as a manual task and as an unresolved classification.

On each new view, immediately flag possible damage if the peak calibrated damage score reaches 0.90. Otherwise, after five or more images, require at least 80% agreement and a leading mean score of at least 0.75. A leading damage class can trigger a flag. An intact or kernel outcome additionally requires a peak damage score no greater than 0.25. Defer unresolved cases after ten views. The [policy file](../mobile/assets/policy.json) binds the validation selection to its model hash.

Simulate 100 random permutations of each test nut (seed 991), with no replacement within an inspection. Summarize fractions over all 23,800 sequences. Uncertainty is estimated by resampling whole nuts, including all their sequences, in 3,000 paired bootstrap draws (seed 73). Test-order sensitivity is reported for the original and reversed sequence. Random permutations may expose a defect earlier than a real user would.

## Main findings

| Float32, Pillow decoding | Mean views | Correct / all | Damage recall | Damaged called intact | Manual review |
|---|---:|---:|---:|---:|---:|
| One random photograph | 1 | 94.41% | 87.44% | 12.56% | 0% |
| Ten-view mean | 10 | 98.32% | 94.87% | 5.13% | 0% |
| Ten-view vote | 10 | 99.16% | 97.44% | 2.56% | 0% |
| Sequential rule | 4.47 | 91.55% | 97.37% | 0.14% | 8.40% |

The sequential rule uses 55.3% fewer views than a fixed ten. The paired 95% bootstrap interval for the difference in damage escapes versus the ten-view mean is −10.12 to −1.14 percentage points. The rule also sends work to a human. Counting referrals as unresolved, its correct decision rate fell by 6.77 percentage points. Conditional accuracy among the remaining decisions is 99.95%. The repeated orders are simulations on **78 damaged objects**, not thousands of independent damaged nuts. A zero-error subgroup in this sample cannot rule out future failures.

![Accuracy and damage escapes by capture budget](view-budget.png)

The recorded order produced one damaged nut accepted as intact, while reversing the order produced none. The current benchmark has already been examined during development. Results are exploratory. The field protocol reserves new objects for independent assessment.

## What changed with the decoder?

Keeping Float32 weights fixed, switching from Pillow to TensorFlow JPEG decoding changed 19 of 2,380 top labels. The average absolute channel difference was only 1.81 on a 0–255 scale. TensorFlow decoding reproduced the archived 94.79% image and 98.74% nut accuracy. The Pillow path yielded 94.41% and 98.32%. These are reference pipelines. Dart uses its own JPEG decoder, so exact equivalence cannot be assumed.

## Error analysis

![Two damaged nuts with activation and occlusion maps](../experiments/results/explain/attribution.png)

The maps show the most confident correct and incorrect damage examples among first views. The [Grad-CAM](https://openaccess.thecvf.com/content_iccv_2017/html/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.html) weights are the winning logit's exact gradients through global average pooling and the linear classifier. Occlusion replaces one 32 × 32 patch with gray. Both are sensitivity probes. They cannot localize a true lesion without defect annotations.

On one fixed view per test nut, masking everything except the outer eight pixels reduced accuracy from 89.08% to 37.82%. A rim can still contain shell pixels. The masking intervention changes the input distribution. This experiment does not establish background independence. See [source images and attribution](ATTRIBUTION.md).

## Next independent test

Follow the [prospective phone protocol](field/PROTOCOL.md) with unseen lots and devices. Record review workload, false flags, escapes and retakes. Keep the same model and policy until the field report is frozen.
