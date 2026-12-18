"""
Downloads the Hazards&Robots dataset (Zenodo record 7859211, CC-BY-4.0).
Source page (verify any time): https://zenodo.org/records/7859211
"""

import argparse
import hashlib
import sys
from pathlib import Path
from urllib.request import urlretrieve

FILES = {
    "metadata.zip": (
        "https://zenodo.org/records/7859211/files/metadata.zip?download=1",
        "7a944ed2fc9aa1a36ba93a836cc42634",
    ),
    "embeddings.zip": (
        "https://zenodo.org/records/7859211/files/embeddings.zip?download=1",
        "daf367e1c7889d325c653e57406c76c6",
    ),
    "validation_set.zip": (
        "https://zenodo.org/records/7859211/files/validation_set.zip?download=1",
        "9d01375386538dc1452d4e6027034999",
    ),
    "README.md": (
        "https://zenodo.org/records/7859211/files/README.md?download=1",
        "99e9d0db1ad78e02240eb0f5066daf02",
    ),
}

FULL_EXTRA = {
    "training_set.zip": (
        "https://zenodo.org/records/7859211/files/training_set.zip?download=1",
        "521d25e4db72cb789272b491adc29996",
    ),
}


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def progress(block_num, block_size, total_size):
    downloaded = block_num * block_size
    pct = min(100, downloaded * 100 // total_size) if total_size > 0 else 0
    mb_done = downloaded / (1024 * 1024)
    mb_total = total_size / (1024 * 1024)
    sys.stdout.write(f"\r    {mb_done:7.1f} / {mb_total:7.1f} MB  ({pct}%)")
    sys.stdout.flush()


def download_file(name: str, url: str, expected_md5: str, dest_dir: Path):
    dest_path = dest_dir / name

    if dest_path.exists():
        print(f"  {name}: already exists, checking checksum...")
        if md5sum(dest_path) == expected_md5:
            print(f"  {name}: OK (checksum matches), skipping re-download.")
            return
        print(f"  {name}: checksum MISMATCH on existing file, re-downloading.")
        dest_path.unlink()

    print(f"  Downloading {name} ...")
    urlretrieve(url, dest_path, reporthook=progress)
    print()

    print(f"  Verifying checksum for {name} ...")
    actual_md5 = md5sum(dest_path)
    if actual_md5 != expected_md5:
        print(f"  CHECKSUM MISMATCH for {name}!")
        print(f"    expected: {expected_md5}")
        print(f"    got:      {actual_md5}")
        print(f"  Delete {dest_path} and re-run this script.")
        sys.exit(1)
    print(f"  {name}: checksum OK.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dest", default="./data/robot/corridors_v3", help="Destination folder"
    )
    parser.add_argument(
        "--full", action="store_true", help="Also download training_set.zip (2.9 GB)"
    )
    args = parser.parse_args()

    dest_dir = Path(args.dest)
    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading to: {dest_dir.resolve()}\n")

    files_to_get = dict(FILES)
    if args.full:
        files_to_get.update(FULL_EXTRA)

    for name, (url, md5) in files_to_get.items():
        download_file(name, url, md5, dest_dir)
        print()

    print("Done. Unzip with e.g. (PowerShell):")
    print(
        f'  Expand-Archive -Path "{dest_dir}\\metadata.zip" -DestinationPath "{dest_dir}\\metadata"'
    )
    print(
        f'  Expand-Archive -Path "{dest_dir}\\embeddings.zip" -DestinationPath "{dest_dir}\\embeddings"'
    )
    print(
        f'  Expand-Archive -Path "{dest_dir}\\validation_set.zip" -DestinationPath "{dest_dir}\\validation_set"'
    )


if __name__ == "__main__":
    main()
