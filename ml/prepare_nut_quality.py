"""Verify Güneş V2 and reproduce the immutable split without overwriting it."""

import argparse
import random
import shutil
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image
from quality import (
    BASE,
    LABELS,
    RAW,
    ROOT,
    RUNS,
    SPLITS,
    csv_out,
    manifests,
    read_csv,
    sha,
    validate,
    write,
)

DIGEST = "b7c1b3ea9d1d1aec7252966d59ef2fc84d6d60a670eeecd4f8b1868de2a7ff31"


def extract(archive, root):
    if sha(archive) != DIGEST:
        raise ValueError("Expected the published inner nuts.zip (Güneş V2)")
    with zipfile.ZipFile(archive) as z:
        for member in z.infolist():
            parts = Path(member.filename).parts
            if member.is_dir() or not parts:
                continue
            if parts[0] == "nuts":
                parts = parts[1:]
            dest = root.joinpath(*parts)
            if not dest.resolve().is_relative_to(root.resolve()):
                raise ValueError(dest)
            if dest.exists():
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            with z.open(member) as source, dest.open("xb") as target:
                shutil.copyfileobj(source, target)


def inspect(row):
    path = ROOT / row["file"]
    with Image.open(path) as im:
        im.load()
    return sha(path)


def prepare(root, out, seed):
    groups = defaultdict(list)
    for row in read_csv(root / "nuts.csv"):
        label = row["nut_class_name"]
        fname = row["nut_image_name"].replace("damaged_nuts_", "damaged_nut_")
        file = (root / label / fname).resolve().relative_to(ROOT).as_posix()
        groups[label, row["nut_id"]].append(
            dict(
                file=file,
                label=label,
                label_id=str(LABELS.index(label)),
                nut_id=row["nut_id"],
            )
        )
    rng = random.Random(seed)
    data = {s: [] for s in SPLITS}
    for label in LABELS:
        keys = [k for k in groups if k[0] == label]
        rng.shuffle(keys)
        a = round(len(keys) * 0.70)
        b = a + round(len(keys) * 0.15)
        for split, part in zip(SPLITS, [keys[:a], keys[a:b], keys[b:]]):
            data[split].extend(r for k in part for r in groups[k])
    n = validate(data)
    rows = sum(data.values(), [])
    if n != 1577 or len(rows) != 15770:
        raise ValueError("Unexpected dataset size")
    same = data == manifests()
    if seed == 42 and not same:
        raise ValueError("Split differs from recorded baseline")
    if out.resolve() == BASE.resolve():
        raise ValueError("Protected baseline")
    with ThreadPoolExecutor(4) as pool:
        hashes = list(pool.map(inspect, rows))
    if len(set(hashes)) != len(rows):
        raise ValueError("Duplicate images")
    for s in SPLITS:
        csv_out(out / f"{s}.csv", data[s])
    csv_out(
        out / "checksums.csv",
        [dict(file=r["file"], sha256=h) for r, h in zip(rows, hashes)],
    )
    report = dict(
        seed=seed,
        images=len(rows),
        nuts=n,
        exact_duplicates=0,
        overlap=0,
        unreadable=0,
        baseline_match=same,
        checksums_sha256=sha(out / "checksums.csv"),
    )
    write(out / "audit.json", report)
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--archive", type=Path)
    p.add_argument("--root", type=Path, default=RAW)
    p.add_argument("--output", type=Path, default=RUNS / "data")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    if a.archive:
        extract(a.archive, a.root)
    prepare(a.root, a.output, a.seed)
