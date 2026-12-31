"""Shared, portable I/O for all nut inspection experiments."""

import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "ml/output/nut_quality"
RUNS = ROOT / "experiments/runs"
RAW = ROOT / "sample_data/raw_candidates/nuts"
LABELS = ("quality_nuts", "nuts_kernel", "damaged_nuts")
SPLITS = ("train", "val", "test")


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False) + "\n",
        encoding="utf8",
    )


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def csv_out(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def manifests(folder=BASE):
    data = {s: read_csv(Path(folder) / f"{s}.csv") for s in SPLITS}
    validate(data)
    return data


def validate(data):
    ids, paths = {}, set()
    for split, rows in data.items():
        groups = Counter()
        if set(r["label"] for r in rows) != set(LABELS):
            raise ValueError(f"Missing or unknown class in {split}")
        for r in rows:
            key = r["nut_id"].strip()
            p = r["file"].replace("\\", "/")
            r["file"] = p
            if not key or ids.setdefault(key, (split, r["label"])) != (
                split,
                r["label"],
            ):
                raise ValueError(f"Cross-split or conflicting ID {key}")
            if str(LABELS.index(r["label"])) != r["label_id"]:
                raise ValueError("Invalid label mapping")
            if (
                p in paths
                or ".." in Path(p).parts
                or Path(p).anchor
                or ":" in p
                or not p.startswith(
                    "sample_data/raw_candidates/nuts/" + r["label"] + "/"
                )
            ):
                raise ValueError(f"Duplicate or unsafe path {p}")
            paths.add(p)
            groups[key] += 1
        if set(groups.values()) != {10}:
            raise ValueError(f"Expected ten views per object in {split}")
    return len(ids)


def balanced(rows, count, seed=42):
    """Round robin across classes and physical IDs before reusing any nut."""
    if count <= 0 or count > len(rows):
        raise ValueError("Invalid sample size")
    rng = random.Random(seed)
    streams = []
    for label in LABELS:
        by_id = defaultdict(list)
        for r in rows:
            if r["label"] == label:
                by_id[r["nut_id"]].append(r)
        groups = list(by_id.values())
        rng.shuffle(groups)
        for g in groups:
            rng.shuffle(g)
        streams.append([r for level in zip(*groups, strict=True) for r in level])
    result = []
    while len(result) < count:
        for stream in streams:
            if stream and len(result) < count:
                result.append(stream.pop())
    return result


def image(path):
    with Image.open(path) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB")
        return np.asarray(
            rgb.resize((224, 224), Image.Resampling.NEAREST), dtype=np.uint8
        )


def lite(path, threads=2, preserve=False):
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        from tensorflow.lite.python.interpreter import Interpreter
    interpreter = Interpreter(
        model_path=str(path),
        num_threads=threads,
        experimental_preserve_all_tensors=preserve,
    )
    interpreter.allocate_tensors()
    return interpreter


class Predictor:
    def __init__(self, path, threads=2, preserve=False):
        self.net = lite(path, threads, preserve)
        self.i = self.net.get_input_details()[0]
        self.o = self.net.get_output_details()[0]
        if list(self.i["shape"]) != [1, 224, 224, 3] or list(self.o["shape"]) != [1, 3]:
            raise ValueError("Invalid nut model shape")

    def prepare(self, rgb):
        x = rgb.astype(np.float32)[None]
        dt = self.i["dtype"]
        if dt != np.float32:
            scale, zero = self.i["quantization"]
            x = np.clip(
                np.rint(x / scale + zero), np.iinfo(dt).min, np.iinfo(dt).max
            ).astype(dt)
        self.net.set_tensor(self.i["index"], x)

    def result(self):
        p = self.net.get_tensor(self.o["index"])[0].astype(float)
        if self.o["dtype"] != np.float32:
            scale, zero = self.o["quantization"]
            p = (p - zero) * scale
        if not np.isfinite(p).all() or np.min(p) < 0 or abs(p.sum() - 1) > 0.05:
            raise ValueError("Invalid score distribution")
        return p / p.sum()

    def __call__(self, rgb):
        self.prepare(rgb)
        self.net.invoke()
        return self.result()
