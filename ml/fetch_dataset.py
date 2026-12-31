"""Download the public CC BY 4.0 dataset via Mendeley Data, verify and audit."""

import shutil
from urllib.request import urlopen
from zipfile import ZipFile

from prepare_nut_quality import DIGEST, extract, prepare
from quality import RAW, RUNS, sha

if __name__ == "__main__":
    folder = RUNS / "downloads"
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / "nuts.zip"
    if not archive.exists():
        url = "https://data.mendeley.com/public-api/zip/dvvx6kst3f/download/2"
        print("Downloading Güneş (2022), Hazelnuts V2. Allow 4 GB of disk space.")
        with (
            urlopen(url, timeout=240) as response,
            (folder / "archive.zip").open("wb") as out,
        ):
            shutil.copyfileobj(response, out, length=1024 * 1024)
        with (
            ZipFile(folder / "archive.zip") as z,
            z.open("Hazelnuts/nuts.zip") as src,
            (folder / "nuts.part").open("wb") as out,
        ):
            shutil.copyfileobj(src, out, length=1024 * 1024)
        if sha(folder / "nuts.part") != DIGEST:
            raise ValueError("Unexpected dataset checksum")
        (folder / "nuts.part").rename(archive)
    extract(archive, RAW)
    prepare(RAW, RUNS / "data", 42)
