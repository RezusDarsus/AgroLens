"""Small diagnostic challenge, not a validation set for a rejection threshold."""

import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter
import skimage
from quality import ROOT, RUNS, Predictor, image, manifests, write, csv_out
from study import calibrated


def quality(x):
    idx = (np.arange(96) * 224) // 96
    y = x[idx[:, None], idx] @ np.array([0.299, 0.587, 0.114])
    mean = y[1:, 1:].mean()
    edges = (abs(y[1:, 1:] - y[:-1, 1:]) + abs(y[1:, 1:] - y[1:, :-1])).mean() / 2
    return "light" if not 30 <= mean <= 240 else "detail" if edges < 2.5 else "pass"


def main():
    net = Predictor(ROOT / "mobile/assets/nut_quality_model.tflite")
    policy = json.loads((ROOT / "mobile/assets/policy.json").read_text())
    rows = []

    def test(key, name, x):
        p = calibrated(net(x), policy["temperature"])
        rows.append(
            dict(
                group=key,
                id=name,
                quality=quality(x),
                top=int(p.argmax()),
                score=float(p.max()),
            )
        )

    for row in manifests()["test"][::10]:
        raw = image(ROOT / row["file"])
        test("reference", row["nut_id"], raw)
        test("dark", row["nut_id"], (raw * 0.1).astype("uint8"))
        test(
            "blur",
            row["nut_id"],
            np.asarray(Image.fromarray(raw).filter(ImageFilter.GaussianBlur(9))),
        )
    folder = Path(skimage.__file__).parent / "data"
    for name in [
        "astronaut.png",
        "brick.png",
        "camera.png",
        "chelsea.png",
        "coffee.png",
        "coins.png",
        "grass.png",
        "gravel.png",
        "moon.png",
        "motorcycle_left.png",
        "page.png",
        "rocket.jpg",
        "text.png",
        "hubble_deep_field.jpg",
    ]:
        test("other", name, image(folder / name))
    for i in [0, 64, 128, 192, 255]:
        test("blank", str(i), np.full((224, 224, 3), i, dtype="uint8"))
    report = dict(skimage=skimage.__version__, groups={})
    for key in sorted({r["group"] for r in rows}):
        subset = [r for r in rows if r["group"] == key]
        report["groups"][key] = dict(
            n=len(subset),
            quality_rejected=sum(r["quality"] != "pass" for r in subset),
            high_score_after_gate=sum(
                r["quality"] == "pass" and r["score"] >= 0.9 for r in subset
            ),
        )
    csv_out(RUNS / "stress/outcomes.csv", rows)
    write(RUNS / "stress/report.json", report)
    print(report)


if __name__ == "__main__":
    main()
