"""Package the reviewable working tree. Never traverse the SDK or field folders."""

from pathlib import Path
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def package(target):
    if target.exists():
        raise FileExistsError(target)
    paths = (
        subprocess.check_output(
            ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            cwd=ROOT,
        )
        .decode()
        .split("\0")
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(
        target, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as z:
        for rel in sorted(set(paths)):
            if not rel:
                continue
            path = ROOT / rel
            if (
                rel.startswith(
                    ("sample_data/", "experiments/runs/", ".work/", "mobile/build/")
                )
                and rel != "sample_data/raw_candidates/sources.json"
            ):
                continue
            if any(part.startswith(".env") for part in path.parts) or path.suffix in (
                ".jks",
                ".keystore",
                ".apk",
                ".zip",
                ".pem",
                ".key",
            ):
                continue
            if (
                not path.is_file()
                or path.is_symlink()
                or not path.resolve().is_relative_to(ROOT)
            ):
                continue
            z.write(path, "AgroLens/" + rel)
    with zipfile.ZipFile(target) as z:
        if z.testzip() is not None:
            raise ValueError("Archive validation failed")
        for item in [
            "README.md",
            "mobile/assets/policy.json",
            "docs/AgroLens-study.pdf",
            "docs/screens/home.png",
            "docs/screens/angles.png",
            "docs/screens/result.png",
            "docs/pixel-benchmark.json",
            "docs/walkthrough.mp4",
            "experiments/results/checksums.json",
            ".github/workflows/quality.yml",
        ]:
            z.getinfo("AgroLens/" + item)
    print(target, target.stat().st_size)


if __name__ == "__main__":
    package(
        Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / ".work/AgroLens-source.zip"
    )
