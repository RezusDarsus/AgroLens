"""Nut-level comparison. Freeze capture rules on validation, then score test once."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from quality import LABELS, RUNS, csv_out, write
from scipy.optimize import minimize_scalar
from scipy.special import softmax


def calibrated(p, t):
    return softmax(np.log(np.clip(p, 1e-8, 1)) / t, axis=-1)


def fit_temperature(p, y):
    logits = np.log(np.clip(p, 1e-8, 1))

    def loss(t):
        return -np.log(
            softmax(logits / t, axis=1)[np.arange(len(y)), y].clip(1e-12)
        ).mean()

    return float(minimize_scalar(loss, bounds=(0.25, 5), method="bounded").x)


def reliability(p, y):
    conf = p.max(1)
    ok = p.argmax(1) == y
    bins = np.minimum((conf * 10).astype(int), 9)
    table = []
    for b in np.unique(bins):
        subset = bins == b
        table.append(
            dict(
                bin=int(b),
                n=int(subset.sum()),
                confidence=float(conf[subset].mean()),
                accuracy=float(ok[subset].mean()),
            )
        )
    return dict(
        ece=sum(abs(r["accuracy"] - r["confidence"]) * r["n"] / len(y) for r in table),
        brier=float(np.square(p - np.eye(3)[y]).sum(1).mean()),
        bins=table,
    )


def group(data):
    ids = data["nut_id"]
    keys = np.unique(ids)
    groups = [np.flatnonzero(ids == k) for k in keys]
    if any(len(g) != 10 or len(set(data["y"][g])) != 1 for g in groups):
        raise ValueError("Inconsistent physical groups")
    return data["p"][groups], data["y"][np.array(groups)[:, 0]], keys


def interval(a):
    n = len(a)
    f = float(np.mean(a))
    z = 1.95996398454
    u = z * z / n
    d = z * np.sqrt((f * (1 - f) + u / 4) / n)
    return [float((f + u / 2 + s * d) / (1 + u)) for s in (-1, 1)]


def bootstrap(values, seed=73):
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(values), size=(3000, len(values)))
    return np.quantile(np.asarray(values)[draws].mean(1), [0.025, 0.975]).tolist()


def metrics(pred, y):
    """pred[nut, subset] with 3 denoting manual review."""
    true = y[:, None]
    return dict(
        accuracy=float((pred == true).mean()),
        in_shell_accuracy=float((pred[y != 1] == true[y != 1]).mean()),
        damage_recall=float((pred[y == 2] == 2).mean()),
        false_accept=float((pred[y == 2] == 0).mean()),
        false_flag=float((pred[y == 0] == 2).mean()),
        review_rate=float((pred == 3).mean()),
    )


def combine(x):
    mean = x.mean(-2)
    yield "mean", mean.argmax(-1)
    votes = np.eye(3)[x.argmax(-1)].sum(-2)
    yield "vote", (votes + mean * 0.1).argmax(-1)
    yield "log_mean", np.log(x.clip(1e-8)).mean(-2).argmax(-1)
    yield "weighted", (x * x.max(-1, keepdims=True)).sum(-2).argmax(-1)
    for name, damage in [
        ("max_damage", x[..., 2].max(-1)),
        ("noisy_or", 1 - (1 - x[..., 2]).prod(-1)),
    ]:
        yield name, np.where(damage >= 0.5, 2, mean[..., :2].argmax(-1))


def fixed(p, y):
    """All 1,023 non-empty subsets, equally weighted within each nut and budget."""
    rows = []
    baseline = (p.mean(1).argmax(1) == y).astype(float)
    for k in range(1, 11):
        indices = np.array(list(itertools.combinations(range(10), k)))
        for name, pred in combine(p[:, indices]):
            correct = (pred == y[:, None]).mean(1)
            lo, hi = bootstrap(correct - baseline)
            rows.append(
                dict(
                    method=name,
                    views=k,
                    subsets=len(indices),
                    **metrics(pred, y),
                    delta_accuracy=float((correct - baseline).mean()),
                    paired_lo=lo,
                    paired_hi=hi,
                )
            )
    return rows


def decide(x, policy):
    """Asymmetric stopping. Class 3 means abstain after the view budget."""
    n = x.shape[-2]
    avg = x.mean(-2)
    top = avg.argmax(-1)
    peak = x[..., 2].max(-1)
    action = np.full(top.shape, -1)
    # A high damage score is a flag for closer inspection, never a final grade.
    action[peak >= policy["flag"]] = 2
    if n >= policy["minimum"]:
        agree = (x.argmax(-1) == top[..., None]).mean(-1)
        stable = (agree >= 0.8) & (avg.max(-1) >= policy["confidence"])
        action[stable & (top != 2) & (peak <= policy["veto"])] = top[
            stable & (top != 2) & (peak <= policy["veto"])
        ]
        action[stable & (top == 2)] = 2
    if n >= 10:
        action[action == -1] = 3
    return action


def permute(p, seed, repeats):
    order = np.random.default_rng(seed).random((len(p), repeats, 10)).argsort(-1)
    return p[np.arange(len(p))[:, None, None], order]


def sequential(x, policy):
    pred = np.full(x.shape[:2], -1)
    count = np.full(pred.shape, 10)
    for k in range(1, 11):
        now = decide(x[..., :k, :], policy)
        change = (pred == -1) & (now != -1)
        pred[change] = now[change]
        count[change] = k
    return pred, count


def tune(p, y):
    x = permute(p, 123, 24)
    study = []
    for minimum, veto, flag, confidence in itertools.product(
        [3, 5, 7], [0.1, 0.25, 0.4], [0.9, 0.99], [0.75, 0.9]
    ):
        rule = dict(minimum=minimum, veto=veto, flag=flag, confidence=confidence)
        pred, n = sequential(x, rule)
        m = metrics(pred, y)
        # Explicit exploratory cost, not estimated financial losses.
        cost = (
            10 * m["false_accept"]
            + 2 * m["false_flag"]
            + m["review_rate"]
            + 0.015 * n.mean()
            + 0.5 * (1 - m["accuracy"])
        )
        study.append(dict(**rule, **m, mean_views=float(n.mean()), cost=float(cost)))
    best = min(study, key=lambda r: r["cost"])
    return {k: best[k] for k in rule}, study


def run(folder, stem, out):
    def load(split):
        d = folder / f"{stem}_{split}"
        return np.load(d / "scores.npz"), json.loads((d / "benchmark.json").read_text())

    v, vm = load("val")
    t, tm = load("test")
    if vm["sha256"] != tm["sha256"] or set(v["nut_id"]) & set(t["nut_id"]):
        raise ValueError("Incompatible runs or overlapping IDs")
    temp = fit_temperature(v["p"], v["y"])
    val, vy, _ = group(v)
    policy, grid = tune(calibrated(val, temp), vy)
    dest = out / stem
    csv_out(dest / "validation.csv", grid)
    config = dict(
        labels=list(LABELS), model_sha256=vm["sha256"], temperature=temp, **policy
    )
    write(dest / "policy.json", config)
    p, y, keys = group(t)
    raw = p.mean(1)
    pred = raw.argmax(1)
    acc = pred == y
    table = fixed(p, y)
    csv_out(dest / "views.csv", table)
    calibrated_views = calibrated(p, temp)
    decisions, n = sequential(permute(calibrated_views, 991, 100), policy)
    auto = decisions != 3
    correct = decisions == y[:, None]
    escape = (decisions[y == 2] == 0).mean(1)
    adaptive = dict(
        **metrics(decisions, y),
        mean_views=float(n.mean()),
        view_interval=bootstrap(n.mean(1)),
        selective_accuracy=float(correct[auto].mean()) if auto.any() else None,
        escape_ci=bootstrap(escape),
        paired_escape_delta_ci=bootstrap(escape - (pred[y == 2] == 0)),
        paired_correct_delta_ci=bootstrap(correct.mean(1) - acc),
        permutations=100,
    )
    csv_out(
        dest / "nuts.csv",
        [
            dict(
                nut_id=k,
                label=LABELS[y[i]],
                prediction=LABELS[pred[i]],
                mean_views=float(n[i].mean()),
                review=float((decisions[i] == 3).mean()),
                accepted_as_intact=float((decisions[i] == 0).mean()),
            )
            for i, k in enumerate(keys)
        ],
    )
    report = dict(
        benchmark=tm,
        policy=config,
        accuracy_ci=interval(acc),
        damage_recall_ci=interval(acc[y == 2]),
        ten_views=metrics(pred[:, None], y),
        single=table[0],
        adaptive=adaptive,
        n_nuts=len(keys),
        damaged=int((y == 2).sum()),
        confusion=(np.eye(3, dtype=int)[y].T @ np.eye(3, dtype=int)[pred]).tolist(),
        errors=keys[~acc].tolist(),
        raw=reliability(t["p"], t["y"]),
        calibrated=reliability(calibrated(t["p"], temp), t["y"]),
    )
    write(dest / "report.json", report)
    print(stem, report["ten_views"], adaptive, flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--folder", type=Path, default=RUNS / "benchmark")
    a.add_argument(
        "--models",
        nargs="+",
        default=[
            "nut_quality_model_" + k for k in ["float32", "int8", "dynamic_range"]
        ],
    )
    a.add_argument("--out", type=Path, default=RUNS / "study")
    args = a.parse_args()
    for stem in args.models:
        run(args.folder, stem, args.out)
