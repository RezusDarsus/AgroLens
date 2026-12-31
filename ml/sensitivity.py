"""Investigate decoding and view-order effects without fitting to test results."""

import json

import numpy as np
from quality import BASE, ROOT, RUNS, Predictor, image, write
from study import calibrated, group, metrics, sequential


def main():
    import tensorflow as tf

    stem = "nut_quality_model_float32"
    folder = RUNS / "study" / stem
    a = np.load(RUNS / "benchmark" / f"{stem}_test/scores.npz")
    rule = json.loads((folder / "policy.json").read_text())
    p, y, keys = group(a)
    policy_p = calibrated(p, rule["temperature"])
    report = {}
    for name, x in [("recorded", policy_p), ("reversed", policy_p[:, ::-1])]:
        pred, n = sequential(x[:, None], rule)
        report[name] = dict(**metrics(pred, y), mean_views=float(n.mean()))
    predictor = Predictor(BASE / (stem + ".tflite"))
    logits = []
    diff = []
    for file in a["files"]:
        path = ROOT / file
        x = tf.io.decode_jpeg(tf.io.read_file(str(path)), channels=3).numpy()
        if x.shape != (224, 224, 3):
            raise ValueError("Input size changed")
        diff.append(float(np.mean(abs(image(path).astype(float) - x))))
        logits.append(predictor(x))
    q = np.array(logits)
    raw, _, _ = group(dict(p=q, nut_id=a["nut_id"], y=a["y"]))
    pred = raw.mean(1).argmax(1)
    report["tensorflow_decode"] = dict(
        mean_absolute_rgb_change=float(np.mean(diff)),
        image_accuracy=float((q.argmax(1) == a["y"]).mean()),
        top_label_changes=int((q.argmax(1) != a["p"].argmax(1)).sum()),
        nut_metrics=metrics(pred[:, None], y),
        errors=keys[pred != y].tolist(),
    )
    write(folder / "sensitivity.json", report)
    print(report)


if __name__ == "__main__":
    main()
