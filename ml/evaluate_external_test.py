"""Offline field-set audit and evaluation. Never use field labels for tuning."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from quality import LABELS, ROOT, RUNS, Predictor, csv_out, image, read_csv, sha, write
from study import bootstrap, calibrated, decide, metrics

FIELDS = "file,nut_id,view,label,source_id,phone,lighting,background,reviewer,confirmed".split(
    ","
)
CATEGORIES = LABELS + ("other",)


def audit(root, known=None):
    data = read_csv(root / "manifest.csv")
    if not data:
        raise ValueError("Empty manifest. Collect the field set first.")
    seen = set()
    groups = defaultdict(list)
    for r in data:
        if any(not r.get(k, "").strip() for k in FIELDS):
            raise ValueError("Missing metadata")
        if r["label"] not in CATEGORIES or r["confirmed"] != "yes":
            raise ValueError("Unconfirmed or unknown label")
        path = (root / r["file"]).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError("Image outside dataset")
        digest = sha(path)
        if digest in seen or (known and digest in known):
            raise ValueError("Repeated or internal benchmark photo")
        seen.add(digest)
        with Image.open(path) as im:
            im.load()
        groups[r["nut_id"]].append(r)
    for k, g in groups.items():
        g.sort(key=lambda r: int(r["view"]))
        if [int(r["view"]) for r in g] != list(range(1, len(g) + 1)):
            raise ValueError(f"Sequence gap for {k}")
        if any(
            len({r[col] for r in g}) != 1
            for col in ["label", "source_id", "phone", "lighting", "background"]
        ):
            raise ValueError(f"Conflicting metadata for {k}")
        if len(g) != (1 if g[0]["label"] == "other" else 10):
            raise ValueError("Use ten views per nut and one per negative control")
    return groups


def evaluate(root, groups, model, config, out):
    policy = json.loads(config.read_text(encoding="utf8"))
    if policy["model_sha256"] != sha(model) or policy["labels"] != list(LABELS):
        raise ValueError("Wrong model or label order")
    net = Predictor(model)
    results = []
    for k, g in groups.items():
        p = calibrated(
            np.stack([net(image(root / r["file"])) for r in g]), policy["temperature"]
        )
        label = g[0]["label"]
        pred = 3
        for i in range(1, len(g) + 1):
            state = int(decide(p[:i], policy))
            if state >= 0:
                pred = state
                break
        results.append(
            dict(
                nut_id=k,
                phone=g[0]["phone"],
                source=g[0]["source_id"],
                lighting=g[0]["lighting"],
                truth=CATEGORIES.index(label),
                mean=int(p.mean(0).argmax()),
                decision=pred,
                views=i,
                peak=float(p[0].max()),
            )
        )
    csv_out(out / "objects.csv", results)
    nuts = [r for r in results if r["truth"] < 3]
    other = [r for r in results if r["truth"] == 3]
    report = dict(
        manifest_sha256=sha(root / "manifest.csv"),
        model=sha(model),
        policy=sha(config),
        objects=len(nuts),
        negative_controls=len(other),
    )
    if other:
        report["other_high_score_fraction"] = float(
            np.mean([r["peak"] >= 0.9 for r in other])
        )
    if set(r["truth"] for r in nuts) == {0, 1, 2}:
        y = np.array([r["truth"] for r in nuts])
        for key in ["mean", "decision"]:
            pred = np.array([r[key] for r in nuts])
            report[key] = dict(
                **metrics(pred[:, None], y),
                accuracy_ci=bootstrap(pred == y),
                escape_ci=bootstrap(pred[y == 2] == 0),
            )
        report["mean_views"] = float(np.mean([r["views"] for r in nuts]))
        for category in ("phone", "source", "lighting"):
            report[category] = {}
            for k in sorted({r[category] for r in nuts}):
                observations = [r for r in nuts if r[category] == k]
                report[category][k] = dict(
                    n=len(observations),
                    correct=sum(r["decision"] == r["truth"] for r in observations),
                    damaged=sum(r["truth"] == 2 for r in observations),
                    escapes=sum(
                        r["truth"] == 2 and r["decision"] == 0 for r in observations
                    ),
                )
    else:
        report["warning"] = "Missing a class. No aggregate estimate."
    write(out / "report.json", report)
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--data", type=Path, default=ROOT / "sample_data/external_samegrelo_test"
    )
    p.add_argument(
        "--model", type=Path, default=ROOT / "mobile/assets/nut_quality_model.tflite"
    )
    p.add_argument("--policy", type=Path, default=ROOT / "mobile/assets/policy.json")
    p.add_argument("--out", type=Path, default=RUNS / "external")
    p.add_argument("--audit-only", action="store_true")
    p.add_argument("--init", action="store_true")
    a = p.parse_args()
    if a.init:
        (a.data / "images").mkdir(exist_ok=True, parents=True)
        with (a.data / "manifest.csv").open("x", encoding="utf8") as f:
            f.write(",".join(FIELDS) + "\n")
    else:
        known = {r["sha256"] for r in read_csv(RUNS / "data/checksums.csv")}
        groups = audit(a.data, known)
        print(Counter(g[0]["label"] for g in groups.values()))
        if not a.audit_only:
            evaluate(a.data, groups, a.model, a.policy, a.out)
