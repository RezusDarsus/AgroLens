# AgroLens Samegrelo

**Adaptive multi-view hazelnut inspection on Android**

A clean side can hide a damaged shell. AgroLens uses an offline MobileNetV2 classifier to decide whether to request another angle, return a classification or refer a hazelnut for human review. The Flutter app provides guidance in English and Georgian.

[Research brief (5-page PDF)](docs/AgroLens-study.pdf) · [Technical report](docs/TECHNICAL_REPORT.md) · [Experiment guide](ml/README.md) · [Android setup](mobile/README.md) · [Walkthrough](docs/walkthrough.mp4)

## How many views are enough?

On **238 held-out hazelnuts**, the adaptive rule used **4.47 views on average** in simulation, a **55.3% reduction** from ten views. It accepted fewer damaged nuts as intact, but referred **8.40%** of inspections to a person. When every nut required an automated decision, ten-view majority voting performed best among the six fixed methods tested.

The study uses 15,770 photographs of 1,577 hazelnuts from [Hazelnuts V2](https://doi.org/10.17632/dvvx6kst3f.2). All ten views of each nut stay together in one data partition. Independent field validation in Samegrelo, Georgia, is [planned](docs/field/PROTOCOL.md).

## Inspection in practice

<p>
  <img src="docs/screens/home.png" width="30%" alt="Offline hazelnut inspection home screen">
  <img src="docs/screens/angles.png" width="30%" alt="Inspecting the same hazelnut from several angles">
  <img src="docs/screens/result.png" width="30%" alt="Inspection decision and class scores">
</p>

[18-second walkthrough from Pixel screenshots](docs/walkthrough.mp4) · [Georgian interface](docs/screens/georgian.png) · [Device benchmark](mobile/README.md#pixel-10-verification)

On a Pixel 10, the release build took **69 ms median** per bundled image across 30 warm runs, including local file reading, decoding and scoring. This measures processing time only.

Choose **Start inspection → Try a guided sample** to run a held-out sequence through the model. For new inspections, photograph one nut at a time and turn it before each shot. A single clean side can hide a defect. Only save a summary when you want a local history entry.

## Experimental results

All four strategies use the same Float32 TensorFlow Lite predictions with Pillow decoding. The test set includes 78 damaged nuts. The damage error rate measures the proportion of those nuts classified as intact. The overall correct decision rate counts referrals as unresolved.

| Decision rule | Mean views | Correct decisions / all inspections | Damaged called intact | Manual review |
|---|---:|---:|---:|---:|
| One uniformly chosen view | 1 | 94.41% | 12.56% | 0% |
| Mean of ten views | 10 | 98.32% | 5.13% | 0% |
| Ten-view majority vote | 10 | 99.16% | 2.56% | 0% |
| **Adaptive inspection** | **4.47** | **91.55%** | **0.14%** | **8.40%** |

Compared with averaging ten views, the adaptive rule reduced the damaged-to-intact error rate by **4.99 percentage points** (paired 95% bootstrap interval for the reduction, 1.14–10.12 points). The overall correct decision rate fell by 6.77 points.

The fixed methods were evaluated over every nonempty subset of views. The adaptive rule was selected on validation data and evaluated over 100 random view orders per test nut. Bootstrap sampling kept each nut’s orders together. The simulation excludes retakes and capture time.

[Per-nut results](experiments/results/study/nut_quality_model_float32/nuts.csv) · [Six methods across ten view budgets](experiments/results/study/nut_quality_model_float32/views.csv) · [Decision policy](mobile/assets/policy.json)

![Capture budget, accuracy and damaged-to-intact errors](docs/view-budget.png)

## On-device decision process

A calibrated damage score of 0.90 or higher immediately triggers a flag. Other decisions require at least five views, agreement across 80% of views and a mean score of at least 0.75 for the leading class. A single damage score above 0.25 blocks an intact or kernel decision. After ten views, unresolved inspections go to manual review.

```mermaid
flowchart LR
    A[Camera or gallery] --> B{Light, detail and duplicate checks}
    B -->|Retake| A
    B -->|Pass| C[MobileNetV2 on device]
    C --> D[Temperature scaling]
    D --> E{Evidence across angles}
    E -->|Another view| A
    E --> F[Damage flag, estimate or manual review]
    F --> G[Optional local summary]
```

## Robustness and limitations

**JPEG decoding mattered.** The same Float32 weights reproduced the original 94.79% image and 98.74% ten-view results with TensorFlow decoding. Switching to Pillow changed 19 image labels and one nut-level outcome. These reference runs do not establish an Android accuracy figure.

**Validation calibration did not transfer cleanly.** Test expected calibration error rose from 1.00% to 1.85%. Scores remain experimental. Two of fourteen unrelated control images received a score above 90% after the quality filter. Always use one hazelnut.

**Generalisation remains uncertain.** Three frozen ImageNet backbones were each evaluated with three linear classifier seeds. All nine runs correctly classified every test nut after ten-view averaging, even though individual views still produced errors. A new capture domain is the next meaningful test. [Backbone reports](experiments/results/probes) · [Model and deployment card](docs/MODEL_CARD_NUT_QUALITY.md)

![Grad-CAM and occlusion analysis for two damaged nuts](experiments/results/explain/attribution.png)

## Reproduce the project

### Run the Android app

Use Flutter 3.50.4, a Java 21 JDK and an Android SDK. The trained Float32 model and its matching policy are bundled. The original plant-health prototype is archived and excluded from active navigation.

```sh
cd mobile
flutter pub get
flutter test
flutter run
```

### Verify the study

Run these commands from the repository root in a Python 3.11 virtual environment. The stored predictions allow verification without a GPU or the source photographs.

```sh
python -m pip install -r ml/requirements-analysis.txt
python -m pytest -q
python ml/publish_results.py --verify
python ml/study.py --folder experiments/results/benchmark --models nut_quality_model_float32
```

[Full reproduction guide](ml/README.md) · [Field collection protocol](docs/field/PROTOCOL.md) · [Demo checklist](docs/DEMO_CHECKLIST.md)

## Data, citation and license

AgroLens estimates **visible** condition and distinguishes shelled kernels. It cannot diagnose plant diseases, assess internal defects or certify food safety. The model does not have an unknown class.

Photographs and annotations are from Engin Güneş, [Hazelnuts V2](https://doi.org/10.17632/dvvx6kst3f.2), Mendeley Data, 2022, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Samegrelo is the intended evaluation region. [Dataset card](docs/DATASET_CARD_NUT_QUALITY.md) · [Image credits](docs/ATTRIBUTION.md) · [Software citation](CITATION.cff) · [MIT code license](LICENSE)
