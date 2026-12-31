"""Install an evaluated floating-point model with its frozen metadata and parity fixtures."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from quality import BASE, LABELS, ROOT, RUNS, Predictor, image, sha, write
from study import calibrated, decide


def promote(path, report):
    policy = json.loads((report / "policy.json").read_text())
    if sha(path) != policy["model_sha256"] or list(LABELS) != policy["labels"]:
        raise ValueError("Weights and policy do not match")
    net = Predictor(path)
    if net.i["dtype"] != np.float32 or net.o["dtype"] != np.float32:
        raise ValueError("The app requires float input and output")
    folder = ROOT / "mobile/assets"
    fixtures = []
    for label in LABELS:
        rgb = image(folder / f"demo_images/{label}.jpg")
        p = net(rgb)
        fixtures.append(
            dict(
                label=label,
                raw=p.tolist(),
                calibrated=calibrated(p, policy["temperature"]).tolist(),
            )
        )
    cases = []
    for seq in (
        [[0.99, 0.005, 0.005]] * 10,
        [[0.001, 0.001, 0.998]],
        [[0.49, 0.02, 0.49]] * 10,
        [[0.005, 0.99, 0.005]] * 10,
        [[0.99, 0.005, 0.005]] * 2 + [[0.05, 0.05, 0.9]],
    ):
        for k in range(1, len(seq) + 1):
            cases.append(
                dict(views=seq[:k], decision=int(decide(np.array(seq[:k]), policy)))
            )
    write(
        ROOT / "mobile/test/fixtures/inspection.json",
        dict(samples=fixtures, sequences=cases),
    )
    shutil.copyfile(path, folder / "nut_quality_model.tflite")
    write(folder / "policy.json", policy)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument(
        "--model", type=Path, default=BASE / "nut_quality_model_float32.tflite"
    )
    a.add_argument(
        "--report", type=Path, default=RUNS / "study/nut_quality_model_float32"
    )
    args = a.parse_args()
    promote(args.model, args.report)
