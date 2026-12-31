"""Export in isolation. Never promote an untested model into the mobile app."""

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf
from quality import LABELS, ROOT, RUNS, balanced, csv_out, image, manifests, sha, write


def export(model_path, out, count, seed):
    rows = balanced(manifests()["train"], count, seed)
    csv_out(out / "representative.csv", rows)

    def representative():
        for r in rows:
            yield [image(ROOT / r["file"]).astype(np.float32)[None]]

    model = tf.keras.models.load_model(model_path, compile=False)
    report = dict(
        source=model_path.name,
        sha256=sha(model_path),
        labels=LABELS,
        seed=seed,
        calibration_objects=len({r["nut_id"] for r in rows}),
        counts={l: sum(r["label"] == l for r in rows) for l in LABELS},
        models={},
    )
    for variant in ["float32", "dynamic_range", "int8"]:
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        if variant != "float32":
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
        if variant == "int8":
            converter.representative_dataset = representative
            converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
            converter.inference_input_type = tf.int8
            converter.inference_output_type = tf.int8
        path = out / f"balanced_{variant}.tflite"
        path.write_bytes(converter.convert())
        report["models"][variant] = dict(sha256=sha(path), bytes=path.stat().st_size)
        write(out / "export.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=RUNS / "folded.keras")
    p.add_argument("--out", type=Path, default=RUNS / "export")
    p.add_argument("--rep-images", type=int, default=300)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    export(a.model, a.out, a.rep_images, a.seed)
