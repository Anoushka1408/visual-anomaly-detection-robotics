"""Bounded, resumable sampling of the original Corridors/Factory/Tunnel release.

Only full-resolution s1 images are used. Frame identities include scenario and split.
"""
import argparse
import io
import re
import time
import zlib
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.artifacts import sha256, write_csv, write_json
from experiments.downloads import open_zip

SCENARIOS = ("Corridors", "Factory", "Tunnel")


def plan_scenario(names, labels, scenario, train_count=600, val_count=200, test_stride=25):
    if scenario not in SCENARIOS or min(train_count, val_count, test_stride) < 1:
        raise ValueError("Invalid scenario or sample sizes")
    if not {"frame_id", "label"}.issubset(labels) or labels.frame_id.duplicated().any():
        raise ValueError("Labels must have unique frame IDs")
    if labels[["frame_id", "label"]].isna().any().any():
        raise ValueError("Missing labels")
    label_map = labels.set_index("frame_id").label.to_dict()
    rows = []
    for split, archive_split in (("train", "train_set"), ("val", "validation_set"), ("test", "test_set")):
        if scenario != "Corridors" and split != "test":
            continue  # target-scenario data must never fit the source memory/threshold
        pattern = re.compile(rf"^{scenario} v1[.]0/s1_frames/{archive_split}/(\d+)_512_512[.]jpg$")
        candidates = sorted((int(m.group(1)), name) for name in names if (m := pattern.match(name)))
        if not candidates or len({fid for fid, _ in candidates}) != len(candidates):
            raise ValueError(f"Missing or duplicate {scenario}/{split} images")
        if split == "test":
            if set(fid for fid, _ in candidates) != set(label_map):
                raise ValueError(f"{scenario}: test labels do not match archive frame IDs")
            selected = candidates[::test_stride]
        else:
            count = min(len(candidates), train_count if split == "train" else val_count)
            positions = np.unique(np.linspace(0, len(candidates)-1, count).round().astype(int))
            selected = [candidates[i] for i in positions]
        for fid, member in selected:
            rows.append(dict(scenario=scenario, split=split, source_frame_id=fid,
                label=int(label_map[fid]) if split == "test" else 0,
                member=member, path=f"{scenario}/{split}/{fid:06d}.jpg"))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path("data/hazards_original_subset"))
    parser.add_argument("--test-stride", type=int, default=25)
    parser.add_argument("--train-count", type=int, default=600)
    parser.add_argument("--val-count", type=int, default=200)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        parser.error("workers must be between 1 and 8")
    if min(args.test_stride, args.train_count, args.val_count) < 1:
        parser.error("Counts and stride must be positive")
    args.dest.mkdir(parents=True, exist_ok=True)
    frames, sources = [], {}
    for scenario in SCENARIOS:
        url = f"https://zenodo.org/records/7035788/files/{scenario}%20v1.0.zip?download=1"
        print(f"Opening {scenario} archive index", flush=True)
        with open_zip(url) as archive:
            raw_labels = archive.read(f"{scenario} v1.0/frames_labels.csv")
            label_path = args.dest / f"{scenario}_labels.csv"
            label_path.write_bytes(raw_labels)
            plan = plan_scenario(archive.namelist(), pd.read_csv(io.BytesIO(raw_labels)), scenario,
                                 args.train_count, args.val_count, args.test_stride)
            sources[scenario] = {"url": url, "labels_sha256": sha256(label_path),
                                  "selected_frames": len(plan)}
            write_csv(args.dest / f"{scenario}_plan.csv", plan)
            print(f"{scenario}: {len(plan)} planned frames", flush=True)
            if not args.plan_only:
                local = threading.local()
                clients = []
                def download(row):
                    target = args.dest / row.path
                    info = archive.getinfo(row.member)
                    data = target.read_bytes() if target.exists() else b""
                    if len(data) != info.file_size or zlib.crc32(data) != info.CRC:
                        if not hasattr(local, "archive"):
                            local.archive = open_zip(url)
                            clients.append(local.archive)
                        for attempt in range(4):
                            try:
                                data = local.archive.read(row.member)
                                if len(data) != info.file_size or zlib.crc32(data) != info.CRC:
                                    raise ValueError("Archive-member checksum mismatch")
                                target.parent.mkdir(parents=True, exist_ok=True)
                                temporary = target.with_suffix(".tmp")
                                temporary.write_bytes(data)
                                temporary.replace(target)
                                break
                            except Exception:
                                if attempt == 3:
                                    raise
                                time.sleep(2 ** attempt)
                    return sha256(target)
                hashes = []
                try:
                    with ThreadPoolExecutor(max_workers=args.workers) as pool:
                        for i, digest in enumerate(pool.map(download, plan.itertuples()), 1):
                            hashes.append(digest)
                            if i % 100 == 0 or i == len(plan):
                                print(f"{scenario}: {i}/{len(plan)} verified", flush=True)
                finally:
                    for client in clients:
                        client.close()
                plan["sha256"] = hashes
            frames.append(plan)
    combined = pd.concat(frames, ignore_index=True)
    # Global numeric score-cache key, separate from original split-local frame IDs.
    combined.insert(0, "frame_id", np.arange(len(combined)))
    write_csv(args.dest / ("plan.csv" if args.plan_only else "manifest.csv"), combined)
    write_json(args.dest / "provenance.json", {"sources": sources, "release": "7035788 v1.0",
        "test_stride": args.test_stride, "train_count": args.train_count, "val_count": args.val_count,
        "status": "planned" if args.plan_only else "downloaded_and_crc_verified",
        "scope": "Deterministic subset, not a full-test reproduction of published baseline.",
        "recording_independence": "Not established by archive split names."})


if __name__ == "__main__":
    main()
