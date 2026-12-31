"""Grad-CAM for the GAP + linear head and sensitivity to centre masking."""

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from quality import (
    BASE,
    LABELS,
    ROOT,
    RUNS,
    Predictor,
    csv_out,
    image,
    manifests,
    sha,
    write,
)


def gradcam(net, x):
    p = net(x)
    ops = net.net._get_ops_details()
    gap = next(op for op in ops if op["op_name"] == "MEAN")
    fc = next(op for op in ops if op["op_name"] == "FULLY_CONNECTED")
    activation = net.net.get_tensor(gap["inputs"][0])[0]
    w, b = [net.net.get_tensor(i) for i in fc["inputs"][1:]]
    logits = w @ activation.mean((0, 1)) + b
    exp = np.exp(logits - logits.max())
    np.testing.assert_allclose(p, exp / exp.sum(), atol=0.0001)
    # d(logit_c)/d(A_ij) = W_c/(H*W), constant over spatial positions.
    heat = np.maximum(activation @ w[p.argmax()], 0)
    return p, heat / max(heat.max(), 1e-10)


def main():
    path = BASE / "nut_quality_model_float32.tflite"
    net = Predictor(path, preserve=True)
    rows = manifests()["test"]
    output = RUNS / "explain"
    selected = {}
    borders = []
    for r in rows[::10]:
        x = image(ROOT / r["file"])
        p = net(x)
        masked = x.copy()
        masked[8:-8, 8:-8] = 128
        q = net(masked)
        y = int(r["label_id"])
        borders.append(
            dict(
                nut=r["nut_id"],
                truth=y,
                original=int(p.argmax()),
                border=int(q.argmax()),
            )
        )
        kind = "correct" if p.argmax() == y else "error"
        if y == 2 and (kind not in selected or p.max() > selected[kind][0]):
            selected[kind] = (p.max(), r)
    csv_out(output / "border.csv", borders)
    report = dict(
        model=sha(path),
        objects=len(borders),
        sample="first manifest view of each nut",
        original_accuracy=float(
            np.mean([r["truth"] == r["original"] for r in borders])
        ),
        border_accuracy=float(np.mean([r["truth"] == r["border"] for r in borders])),
        examples=[],
    )
    fig, axes = plt.subplots(2, 3, figsize=(9, 6.7), layout="constrained")
    for i, key in enumerate(["correct", "error"]):
        r = selected[key][1]
        x = image(ROOT / r["file"])
        p, heat = gradcam(net, x)
        occ = np.zeros((7, 7))
        for y, z in np.ndindex(7, 7):
            m = x.copy()
            m[y * 32 : y * 32 + 32, z * 32 : z * 32 + 32] = 128
            occ[y, z] = p.max() - net(m)[p.argmax()]
        report["examples"].append(
            dict(
                id=r["nut_id"],
                file=r["file"],
                prediction=LABELS[p.argmax()],
                score=float(p.max()),
                max_drop=float(occ.max()),
            )
        )
        a, b, c = axes[i]
        for ax in axes[i]:
            ax.imshow(x, extent=(0, 1, 0, 1))
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
        a.set_ylabel(f"Nut {r['nut_id']} · {key}")
        a.set_title(
            f"{'Damaged' if p.argmax() == 2 else 'Intact' if p.argmax() == 0 else 'Kernel'}   {p.max():.1%}"
        )
        b.imshow(
            heat,
            cmap="inferno",
            alpha=0.6,
            extent=(0, 1, 0, 1),
            interpolation="bilinear",
            vmin=0,
            vmax=1,
        )
        b.set_title("Grad-CAM · relative intensity")
        drop = c.imshow(
            occ, cmap="RdBu_r", vmin=-0.5, vmax=0.5, extent=(0, 1, 0, 1), alpha=0.8
        )
        c.set_title("Score drop · 32 px mask")
    fig.colorbar(drop, ax=axes[:, 2], shrink=0.65)
    fig.savefig(output / "attribution.png", dpi=155)
    write(output / "report.json", report)
    print(report)


if __name__ == "__main__":
    main()
