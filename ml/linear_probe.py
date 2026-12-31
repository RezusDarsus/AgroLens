"""Matched frozen ImageNet backbones with independently initialized linear heads."""

import argparse
import json
import time

import numpy as np
import torch
import torchvision
from quality import ROOT, RUNS, image, manifests, sha, write
from torch import nn

MODELS = {
    "mobilenet_v2": torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V2,
    "mobilenet_v3_large": torchvision.models.MobileNet_V3_Large_Weights.IMAGENET1K_V2,
    "efficientnet_b0": torchvision.models.EfficientNet_B0_Weights.IMAGENET1K_V1,
}


def extract(name, rows, device, batch):
    backbone = torchvision.models.get_model(name, weights=MODELS[name])
    extractor = (
        nn.Sequential(backbone.features, nn.AdaptiveAvgPool2d(1), nn.Flatten())
        .to(device)
        .eval()
    )
    mu = torch.tensor([0.485, 0.456, 0.406], device=device)
    sd = torch.tensor([0.229, 0.224, 0.225], device=device)
    features = []
    timings = []
    with torch.inference_mode():
        for start in range(0, len(rows), batch):
            if start % (batch * 50) == 0:
                print(name, start, len(rows), flush=True)
            x = np.stack([image(ROOT / r["file"]) for r in rows[start : start + batch]])
            x = ((torch.from_numpy(x).to(device).float() / 255 - mu) / sd).permute(
                0, 3, 1, 2
            )
            if device == "cuda":
                torch.cuda.synchronize()
            t = time.perf_counter()
            features.append(extractor(x).cpu())
            timings.append((time.perf_counter() - t) * 1000 / len(x))
    return torch.cat(features), dict(
        parameters=sum(p.numel() for p in extractor.parameters()),
        median_ms_per_image_batched=float(np.median(timings[1:])),
        batch=batch,
    )


def train(x, y, split_sizes, seed, epochs):
    torch.manual_seed(seed)
    n, v, _ = split_sizes
    model = nn.Linear(x.shape[1], 3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    best = float("inf")
    state = None
    for step in range(epochs):
        for ids in torch.randperm(n).split(128):
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(x[ids]), y[ids])
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            val = nn.functional.cross_entropy(model(x[n : n + v]), y[n : n + v]).item()
            if val < best:
                state = {k: t.clone() for k, t in model.state_dict().items()}
                best = val
                epoch = step + 1
    model.load_state_dict(state)
    return model, epoch


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    a.add_argument("--seeds", nargs="+", type=int, default=[7, 42, 2026])
    a.add_argument("--batch", type=int, default=32)
    a.add_argument("--epochs", type=int, default=12)
    args = a.parse_args()
    data = manifests()
    sizes = [len(g) for g in data.values()]
    rows = sum(data.values(), [])
    y = torch.tensor([int(r["label_id"]) for r in rows])
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(device, torch.__version__, torchvision.__version__, flush=True)
    for name in args.models:
        out = RUNS / "probes" / name
        out.mkdir(parents=True, exist_ok=True)
        x, summary = extract(name, rows, device, args.batch)
        trials = []
        for seed in args.seeds:
            model, epoch = train(x, y, sizes, seed, args.epochs)
            path = out / f"{seed}.pt"
            torch.save(model.state_dict(), path)
            with torch.no_grad():
                p = model(x[sizes[0] + sizes[1] :]).softmax(1).numpy()
            truth = y[-sizes[-1] :].numpy()
            keys = np.array([r["nut_id"] for r in data["test"]])
            groups = np.unique(keys)
            nut = np.stack([p[keys == k].mean(0) for k in groups])
            actual = np.array([truth[keys == k][0] for k in groups])
            np.savez_compressed(out / f"{seed}.npz", p=p, y=truth, nut_id=keys)
            pred = nut.argmax(1)
            trials.append(
                dict(
                    seed=seed,
                    epoch=epoch,
                    head_sha=sha(path),
                    image_accuracy=float((p.argmax(1) == truth).mean()),
                    nut_accuracy=float((pred == actual).mean()),
                    damage_recall=float((pred[actual == 2] == 2).mean()),
                    false_accept=float((pred[actual == 2] == 0).mean()),
                )
            )
        stats = {
            k: dict(
                mean=float(np.mean(v)),
                sd=float(np.std(v, ddof=1)) if len(v) > 1 else None,
            )
            for k in ["image_accuracy", "nut_accuracy", "damage_recall", "false_accept"]
            for v in [[t[k] for t in trials]]
        }
        report = dict(
            name=name,
            torch=str(torch.__version__),
            vision=str(torchvision.__version__),
            device=device,
            weights=str(MODELS[name]),
            epochs=args.epochs,
            **summary,
            trials=trials,
            stats=stats,
        )
        write(out / "report.json", report)
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
