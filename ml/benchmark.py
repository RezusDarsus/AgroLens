"""Score every view with each model on identical pixels. Keep raw predictions."""

import platform
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from quality import BASE, ROOT, RUNS, Predictor, image, manifests, sha, write


def timing(ms):
    return {
        k: round(float(v), 4)
        for k, v in zip(
            ["median_ms", "p95_ms", "mean_ms"],
            [np.median(ms), np.percentile(ms, 95), np.mean(ms)],
        )
    }


def benchmark(model, out, split, rows, threads):
    target = out / f"{model.stem}_{split}"
    target.mkdir(parents=True, exist_ok=True)
    t = perf_counter_ns()
    predict = Predictor(model, threads)
    setup = (perf_counter_ns() - t) / 1e6
    x = image(ROOT / rows[0]["file"])
    for _ in range(10):
        predict(x)
    probs = []
    decode = []
    invoke = []
    total = []
    for idx, r in enumerate(rows):
        t = perf_counter_ns()
        x = image(ROOT / r["file"])
        predict.prepare(x)
        u = perf_counter_ns()
        predict.net.invoke()
        v = perf_counter_ns()
        probs.append(predict.result())
        decode.append((u - t) / 1e6)
        invoke.append((v - u) / 1e6)
        total.append((perf_counter_ns() - t) / 1e6)
        if idx % 500 == 0:
            print(model.stem, split, idx, flush=True)
    y = np.array([int(r["label_id"]) for r in rows])
    p = np.array(probs)
    np.savez_compressed(
        target / "scores.npz",
        p=p,
        y=y,
        nut_id=[r["nut_id"] for r in rows],
        files=[r["file"] for r in rows],
    )
    report = dict(
        model=model.name,
        sha256=sha(model),
        split=split,
        bytes=model.stat().st_size,
        host=platform.system(),
        cpu=platform.processor(),
        threads=threads,
        setup_ms=setup,
        warmups=10,
        n=len(y),
        image_accuracy=float((p.argmax(1) == y).mean()),
        input=str(predict.i["dtype"]),
        preprocessing=timing(decode),
        invoke=timing(invoke),
        end_to_end=timing(total),
    )
    write(target / "benchmark.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    a = ArgumentParser()
    a.add_argument(
        "--models",
        type=Path,
        nargs="+",
        default=[
            BASE / f"nut_quality_model_{s}.tflite"
            for s in ["float32", "int8", "dynamic_range"]
        ],
    )
    a.add_argument("--out", type=Path, default=RUNS / "benchmark")
    a.add_argument(
        "--splits", nargs="+", choices=["val", "test"], default=["val", "test"]
    )
    a.add_argument("--threads", type=int, default=2)
    args = a.parse_args()
    data = manifests()
    for m in args.models:
        for split in args.splits:
            benchmark(m, args.out, split, data[split], args.threads)
