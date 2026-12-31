# Samegrelo phone study

**Status** Prepared for prospective collection. No field results yet.

## Before capture

Lock the app model, policy, release ID and analysis script. Save their SHA-256 hashes before the first field evaluation. Keep all field photos and identifying information off GitHub. Get permission to use samples, disable location tags and avoid faces, documents and recognizable people. Assign anonymous codes to sources and reviewers. Never reuse training or demo images. Keep any practice session separate.

## Sampling plan

Aim for 150 unique objects across at least three independently sourced lots, including 60 visibly damaged in-shell nuts, 60 visually intact in-shell nuts and 30 kernels. Rotate two phones, light conditions and surfaces **within each class and lot**. Give each object one device and one capture condition. Avoid assigning all damaged samples to one phone. This enriched set estimates performance by class. It cannot establish prevalence in commercial lots.

A reviewer inspects the entire item independently, without seeing predictions. A second reviewer checks disputed labels. Separate unresolved examples in a log with the exclusion reason. Visible cracks, missing shell sections or holes support the damaged label. Kernels are a processing state. Internal quality is outside the task.

## At the table

1. Run `python ml/evaluate_external_test.py --init` once. Keep the generated folder in `sample_data/external_samegrelo_test/`.
2. Assign IDs such as S01-N001. Record ten successive views even if the app would stop earlier. Rotate through eight sides, then show the top and base. Keep the nut centered, avoid digital zoom and do not cherry-pick images. Keep a separate count of retakes.
3. Use the camera independently of the app, then save files under `images/`. Enter one row per view in acquisition order. Use relative paths, view numbers 1 through 10, anonymous source and reviewer codes, a device model, lighting and background description. Confirm the label before setting confirmed to yes.
4. Add at least 100 unique single-image controls with label `other` and view 1. Include leaves, empty backgrounds, unrelated nuts, multiple objects, and intentionally poor captures. Record the control type in the background field. Assign a unique object ID to each. No personal images.
5. Run `python ml/evaluate_external_test.py --audit-only`, then omit the flag for scoring. Run dataset preparation first for the internal duplicate check.

Example row for the first angle

```csv
images/S01-N001-01.jpg,S01-N001,1,damaged_nuts,S01,phone-A,shade,wood,R1,yes
```

## Analysis plan

Compare ten-view means and the frozen sequential rule on identical nuts. Primary endpoint is the fraction of damaged nuts accepted as intact. Also report false flags, review fraction, mean photos and accuracy counting manual review as unresolved. Stratify by lot, device and light. Report raw counts with intervals. The bootstrap treats nuts as independent and may understate uncertainty when lots are correlated. Report the high-score rate on controls separately. It is a stress test of the model, not an open-set detector. The script does not simulate the app's capture-quality checks.

Archive the first evaluation before making any adjustments. Use a new independent set to evaluate later changes. Keep any public summary aggregate-only and review it for privacy.
