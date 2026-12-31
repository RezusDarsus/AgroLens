"""Full identical-input Keras/TFLite comparison. Disclose reference provenance."""

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf
from quality import ROOT, RUNS, csv_out, image, manifests, sha, write
from study import group, metrics


def compare(data, p):
    baseline = data["p"]
    y = data["y"]
    if p.shape != baseline.shape or not np.isfinite(p).all():
        raise ValueError("Invalid paired predictions")
    top = baseline.argmax(1)
    estimate = p.argmax(1)
    d = np.abs(p - baseline).max(1)
    return dict(
        n=len(y),
        matches=int((top == estimate).sum()),
        mean_drift=float(d.mean()),
        max_drift=float(d.max()),
        p95_drift=float(np.percentile(d, 95)),
        damage_to_quality_flips=int(((y == 2) & (top == 2) & (estimate == 0)).sum()),
    )


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--model", type=Path, default=RUNS / "folded.keras")
    a.add_argument("--folder", type=Path, default=RUNS / "benchmark")
    a.add_argument("--out", type=Path, default=RUNS / "parity")
    args = a.parse_args()
    rows = manifests()["test"]
    model = tf.keras.models.load_model(args.model, compile=False)
    ref = np.concatenate(
        [
            model(
                np.stack([image(ROOT / r["file"]) for r in rows[i : i + 16]]),
                training=False,
            ).numpy()
            for i in range(0, len(rows), 16)
        ]
    )
    truth = np.array([int(r["label_id"]) for r in rows])
    source = dict(p=ref, nut_id=np.array([r["nut_id"] for r in rows]), y=truth)
    raw, y, _ = group(source)
    report = dict(
        reference=args.model.name,
        sha256=sha(args.model),
        reference_metrics=metrics(raw.mean(1).argmax(1)[:, None], y),
        variants={},
    )
    for path in args.folder.glob("*_test/scores.npz"):
        d = np.load(path)
        if (
            not np.array_equal(d["files"], [r["file"] for r in rows])
            or not np.array_equal(d["y"], truth)
            or not np.array_equal(d["nut_id"], source["nut_id"])
        ):
            raise ValueError("Misaligned predictions")
        views, _, _ = group(d)
        report["variants"][path.parent.name] = dict(
            image=compare(source, d["p"]),
            nut=compare(dict(p=raw.mean(1), y=y), views.mean(1)),
        )
        csv_out(
            args.out / f"{path.parent.name}.csv",
            [
                dict(
                    file=r["file"],
                    nut_id=r["nut_id"],
                    truth=r["label_id"],
                    reference=int(b.argmax()),
                    candidate=int(p.argmax()),
                    max_drift=float(abs(p - b).max()),
                )
                for r, b, p in zip(rows, ref, d["p"])
            ],
        )
    if not report["variants"]:
        raise ValueError("Run benchmark first")
    write(args.out / "report.json", report)
    print(report)


if __name__ == "__main__":
    main()
