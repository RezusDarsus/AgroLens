# Hazelnuts V2 dataset card

Engin Güneş (2022), [Hazelnuts, Mendeley Data V2](https://data.mendeley.com/datasets/dvvx6kst3f/2), DOI 10.17632/dvvx6kst3f.2, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [credits and modifications](ATTRIBUTION.md). The original collection is third-party data. Samegrelo is the intended evaluation context.

| Physical nuts | Intact | Kernel | Damaged | Total | Images |
|---|---:|---:|---:|---:|---:|
| Train | 374 | 366 | 363 | 1,103 | 11,030 |
| Validation | 80 | 78 | 78 | 236 | 2,360 |
| Test | 81 | 79 | 78 | 238 | 2,380 |

Each object has ten photographs. [Preparation](../ml/prepare_nut_quality.py) corrects the damaged filename prefix, splits within class by physical nut with seed 42, checks every pair of partitions and fails on inconsistent labels, unreadable images, duplicate file content, incomplete groups or unexpected changes to the published manifests. The downloaded archive reproduced every recorded split row after path normalization. [Audit](../experiments/results/data/audit.json) · [SHA-256 inventory](../experiments/results/data/checksums.csv).

Class IDs remain 0 for `quality_nuts`, 1 for `nuts_kernel` and 2 for `damaged_nuts`. The object label may describe a defect hidden in a particular view. Class balance is curated. Capture conditions, device diversity and deployment prevalence are insufficient to establish performance on farmer photographs. No original Georgian collection, independent negative class or verified plant-disease labels are included.

The historical manifests contain Windows path separators. The current loader normalizes them on all platforms. The separate plant-health candidate collection is excluded.
