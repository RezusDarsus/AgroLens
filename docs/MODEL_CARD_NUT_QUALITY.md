# AgroLens Android model card

## Intended use

Offline visual triage of a single hazelnut, with a person inspecting ambiguous cases or possible damage. The classifier distinguishes intact shells, kernels and visible shell damage. The output does not establish food safety, plant health, internal quality, freshness, regional suitability or commercial grade.

## What ships

The app includes the archived Float32 MobileNetV2 TFLite export. Input is a single 224 × 224 RGB float tensor in the 0–255 range. Orientation is applied before pixel-centred nearest-neighbour resizing. The graph rescales channels internally. The output is three scores ordered as `quality_nuts`, `nuts_kernel`, `damaged_nuts`. The [policy](../mobile/assets/policy.json) pins the model hash, class order, temperature and stopping thresholds. If loading fails, the inspection action is unavailable.

The original Keras pipeline froze ImageNet features for eight epochs and fine-tuned the last 30 backbone layers for three further epochs. The exact training checkpoint is missing. A [recovered Keras inference graph](../ml/recover_inference.py) contains folded Float32 weights for score comparison and fresh quantization. Comparing with that graph cannot validate the missing historical checkpoint independently.

## Full held-out evaluation

| Export | Size (MiB) | Image accuracy | Ten-view correct | Damaged identified | CPU p50 invoke |
|---|---:|---:|---:|---:|---:|
| Float32 | 8.49 | 94.41% | 234/238 | 74/78 | 18.33 ms |
| Dynamic range | 2.41 | 93.07% | 232/238 | 72/78 | 107.33 ms |
| Original INT8 | 2.61 | 92.77% | 233/238 | 73/78 | 12.90 ms |
| Fresh INT8 | 2.58 | 92.65% | 232/238 | 72/78 | 14.29 ms |

Every variant used all 2,380 test views with Pillow decoding. Ten-view results use raw probabilities before the sequential rule. Timing used LiteRT 2.2.0 on Windows, two threads and ten warmups. Measurements were made with competing workloads, so times are descriptive only. They exclude preprocessing. [Host runs](../experiments/results/benchmark) include p95, end-to-end time and setup. [Full parity results](../experiments/results/parity/report.json) cover each image and each physical nut.

Float32 retains the reference weights, has the highest observed damage recall among these four fixed deployments and supports the current Flutter tensor interface. The study examined the existing test results during development. Size and speed should be revisited on phones with a new holdout. INT8 input/output requires explicit quantization support in Flutter before deployment. The original dynamic-range model remains under `ml/output/nut_quality` for historical comparison.

## Reliability

The app rescales scores with a validation-fitted temperature. Test calibration became slightly worse. The guided policy abstains at ten views when evidence remains weak. A single photograph is a preview. See [research methods](TECHNICAL_REPORT.md) for the cost function, false-acceptance definition and order sensitivity.

The capture heuristic checks brightness and adjacent-pixel contrast. It also skips byte-identical files from an inspection. The model cannot reliably reject unrelated objects, verify that all images depict one nut, or recognize similar repeated angles. The [diagnostic challenge](../experiments/results/stress/report.json) approximates the quality checks in Python. It uses first views, artificially degraded copies, five blank fields and fourteen bundled scikit-image example files. This small convenience sample cannot estimate field sensitivity or specificity.

All score-based claims are limited to the public benchmark. [Georgian field validation](field/PROTOCOL.md) is pending.
