import json
from collections import Counter

import numpy as np
import pytest
from evaluate_external_test import audit
from PIL import Image
from quality import (
    BASE,
    LABELS,
    ROOT,
    balanced,
    csv_out,
    image,
    manifests,
    sha,
    validate,
)
from study import (
    calibrated,
    decide,
    fit_temperature,
    fixed,
    group,
    interval,
    metrics,
    permute,
    sequential,
)


def test_split_integrity_and_sampling():
    data = manifests()
    assert validate(data) == 1577
    assert [len(v) for v in data.values()] == [11030, 2360, 2380]
    r = balanced(data["train"], 300)
    assert len({a["nut_id"] for a in r}) == 300
    assert Counter(a["label"] for a in r) == dict.fromkeys(LABELS, 100)
    assert r == balanced(data["train"], 300)
    assert r != balanced(data["train"], 300, seed=19)


@pytest.mark.parametrize("a,b", [("val", "test"), ("train", "val"), ("train", "test")])
def test_overlap(a, b):
    d = manifests()
    d[b][0]["nut_id"] = d[a][0]["nut_id"]
    with pytest.raises(ValueError):
        validate(d)


def test_metrics():
    y = np.array([0, 1, 2])
    p = np.array([[0, 3], [1, 1], [0, 2]])
    m = metrics(p, y)
    assert m["false_accept"] == 0.5 and m["damage_recall"] == 0.5
    assert m["review_rate"] == pytest.approx(1 / 6)
    assert m["accuracy"] == pytest.approx(4 / 6)
    assert interval(np.arange(78) < 75) == pytest.approx([0.8929, 0.98683], abs=0.0001)


def test_temperature_and_policy():
    p = np.tile(np.eye(3) * 0.97 + 0.01, (10, 1, 1)).transpose(1, 0, 2)
    y = np.arange(3)
    t = fit_temperature(p[:, 0], y)
    assert 0.25 <= t <= 5
    x = calibrated(p, t)
    assert np.allclose(x.sum(-1), 1)
    policy = dict(minimum=3, confidence=0.8, veto=0.2, flag=0.9)
    pred, n = sequential(permute(p, 1, 12), policy)
    assert (pred == y[:, None]).all()
    assert (n == np.array([3, 3, 1])[:, None]).all()
    assert int(decide(np.tile([0.49, 0.02, 0.49], (10, 1)), policy)) == 3
    assert int(decide(np.array([[0.99, 0.005, 0.005]]), policy)) == -1
    assert int(decide(np.array([[0.03, 0.01, 0.96]]), policy)) == 2


def test_view_subsets_are_exhaustive_and_paired():
    p = np.repeat(np.eye(3)[:, None], 10, axis=1)
    rows = fixed(p, np.arange(3))
    assert len(rows) == 60
    assert sum(r["subsets"] for r in rows if r["method"] == "mean") == 1023
    assert all(
        r["accuracy"] == 1 and r["paired_lo"] == 0 and r["paired_hi"] == 0 for r in rows
    )


def test_invalid_group():
    with pytest.raises(ValueError):
        group(dict(nut_id=np.array(["i"] * 9), y=np.ones(9)))


def test_external(tmp_path):
    rows = []
    for i in range(10):
        f = f"{i}.png"
        Image.new("RGB", (8, 8), (i, 0, 0)).save(tmp_path / f)
        rows.append(
            dict(
                file=f,
                nut_id="N1",
                label="damaged_nuts",
                source_id="L1",
                reviewer="R",
                confirmed="yes",
                phone="A",
                view=i + 1,
                lighting="shade",
                background="wood",
            )
        )
    csv_out(tmp_path / "manifest.csv", rows)
    assert len(audit(tmp_path)) == 1
    with pytest.raises(ValueError):
        audit(tmp_path, {sha(tmp_path / "1.png")})
    rows[-1]["confirmed"] = "no"
    csv_out(tmp_path / "manifest.csv", rows)
    with pytest.raises(ValueError):
        audit(tmp_path)


def test_mobile_bundle():
    folder = ROOT / "mobile/assets"
    cfg = json.loads((folder / "policy.json").read_text())
    assert cfg["model_sha256"] == sha(folder / "nut_quality_model.tflite")
    assert (
        cfg["labels"]
        == list(LABELS)
        == (folder / "nut_quality_labels.txt").read_text().splitlines()
    )
    assert sha(BASE / "nut_quality_model_float32.tflite") == cfg["model_sha256"]
    assert cfg["minimum"] >= 2


def test_pixel_fixture(tmp_path):
    rgb = np.arange(3 * 7 * 5, dtype="uint8").reshape(5, 7, 3)
    p = tmp_path / "fixture.png"
    Image.fromarray(rgb).save(p)
    assert image(p)[32, 41].tolist() == [3, 4, 5]
