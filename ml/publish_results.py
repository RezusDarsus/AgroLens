"""Copy only auditable, aggregate internal evidence and pseudonymous public IDs."""

import json
import shutil

import numpy as np
from quality import ROOT, RUNS, sha, write
from study import group, metrics

DEST = ROOT / "experiments/results"


def publish(runs=RUNS, dest=DEST):
    paths = [
        "data/audit.json",
        "stress/report.json",
        "stress/outcomes.csv",
        "data/checksums.csv",
        "export/export.json",
        "export/representative.csv",
        "parity/report.json",
        "explain/report.json",
        "explain/border.csv",
        "explain/attribution.png",
        "study/nut_quality_model_float32/sensitivity.json",
    ]
    for stem in (
        "nut_quality_model_float32",
        "nut_quality_model_int8",
        "balanced_int8",
        "nut_quality_model_dynamic_range",
    ):
        paths.extend(
            f"study/{stem}/{f}"
            for f in [
                "report.json",
                "views.csv",
                "validation.csv",
                "nuts.csv",
                "policy.json",
            ]
        )
        for split in ["val", "test"]:
            paths.extend(
                f"benchmark/{stem}_{split}/{f}"
                for f in ["scores.npz", "benchmark.json"]
            )
    for model in ["mobilenet_v2", "mobilenet_v3_large", "efficientnet_b0"]:
        paths.append(f"probes/{model}/report.json")
        for seed in [7, 42, 2026]:
            paths.append(f"probes/{model}/{seed}.npz")
    missing = [p for p in paths if not (runs / p).is_file()]
    if missing:
        raise FileNotFoundError(missing)
    for p in paths:
        target = dest / p
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(runs / p, target)
    write(dest / "checksums.json", {p: sha(dest / p) for p in paths})
    verify(dest)


def verify(dest=DEST):
    for p, d in json.loads((dest / "checksums.json").read_text()).items():
        if sha(dest / p) != d:
            raise ValueError(p)
    for folder in (dest / "study").iterdir():
        if not folder.is_dir():
            continue
        report = json.loads((folder / "report.json").read_text())
        data = np.load(dest / "benchmark" / f"{folder.name}_test/scores.npz")
        p, y, _ = group(data)
        measured = metrics(p.mean(1).argmax(1)[:, None], y)
        if measured != report["ten_views"] or len(y) != 238:
            raise ValueError(folder)
    print("Checksums and ten-view results verified.")


if __name__ == "__main__":
    import sys

    if "--verify" in sys.argv:
        verify()
    else:
        publish()
