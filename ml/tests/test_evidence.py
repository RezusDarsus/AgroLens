"""Regression checks for the versioned analysis, independent of TensorFlow."""

import json

import numpy as np
import pytest
from quality import ROOT, read_csv
from study import group, metrics, permute, sequential, calibrated

DEST = ROOT / "experiments/results"
STEM = "nut_quality_model_float32"


@pytest.mark.skipif(
    not (DEST / "checksums.json").exists(),
    reason="The measurement snapshot is not installed",
)
def test_replay_mobile_rule():
    config = json.loads((ROOT / "mobile/assets/policy.json").read_text())
    report = json.loads((DEST / "study" / STEM / "report.json").read_text())
    assert config == report["policy"]
    raw = np.load(DEST / "benchmark" / f"{STEM}_test/scores.npz")
    p, y, ids = group(raw)
    views = permute(calibrated(p, config["temperature"]), 991, 100)
    decisions, count = sequential(views, config)
    m = metrics(decisions, y)
    assert m["false_accept"] == pytest.approx(report["adaptive"]["false_accept"])
    assert count.mean() == pytest.approx(report["adaptive"]["mean_views"])
    assert m["review_rate"] == pytest.approx(report["adaptive"]["review_rate"])
    assert np.all((count >= 1) & (count <= 10))
    assert np.all(count[decisions == 3] == 10)
    assert len(set(ids)) == 238


@pytest.mark.skipif(
    not (DEST / "checksums.json").exists(),
    reason="The measurement snapshot is not installed",
)
def test_all_architecture_probes_use_identical_holdout():
    test = read_csv(ROOT / "ml/output/nut_quality/test.csv")
    for model in ["mobilenet_v2", "mobilenet_v3_large", "efficientnet_b0"]:
        results = json.loads((DEST / "probes" / model / "report.json").read_text())
        for trial in results["trials"]:
            raw = np.load(DEST / "probes" / model / f"{trial['seed']}.npz")
            np.testing.assert_array_equal(raw["nut_id"], [r["nut_id"] for r in test])
            np.testing.assert_array_equal(raw["y"], [int(r["label_id"]) for r in test])
            p, y, _ = group(raw)
            assert (p.mean(1).argmax(1) == y).mean() == pytest.approx(
                trial["nut_accuracy"]
            )


def test_sample_sequence_is_the_same_test_object():
    import hashlib

    rows = [
        r
        for r in read_csv(ROOT / "ml/output/nut_quality/test.csv")
        if r["nut_id"] == "105"
    ]
    assert len(rows) == 10
    if not (DEST / "data/checksums.csv").exists():
        pytest.skip("Missing image checksums")
    known = {r["file"]: r["sha256"] for r in read_csv(DEST / "data/checksums.csv")}
    for i, row in enumerate(rows):
        image = ROOT / f"mobile/assets/demo_images/angle_{i}.jpg"
        assert (
            hashlib.sha256(image.read_bytes()).hexdigest()
            == known[row["file"].replace(chr(92), "/")]
        )
