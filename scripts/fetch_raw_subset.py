"""
Fetch a SMALL, planned sample of raw Hazards&Robots images for the PatchCore run,
without downloading the full 11 GB of training/test zips.

Train/test images are read straight out of the zips on Zenodo using HTTP range
requests (needs: pip install remotezip). RESUMABLE: re-run it and files that
already exist are skipped. Or point --train-source / --test-source at a zip
file already on disk.

Writes <dest>/train, <dest>/val, <dest>/test and <dest>/manifest.csv
"""
import argparse
import json
import re
import shutil
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

TEST_URL = "https://zenodo.org/records/7859211/files/test_set.zip?download=1"
TRAIN_URL = "https://zenodo.org/records/7859211/files/training_set.zip?download=1"
ID_RE = re.compile(r"(\d+)_\d+_\d+\.jpe?g$", re.IGNORECASE)
RARE_MAX_FRAMES = 600


def evenly_spaced(ids, k):
    ids = np.asarray(sorted(ids))
    if len(ids) <= k:
        return ids
    pos = np.unique(np.linspace(0, len(ids) - 1, k).round().astype(int))
    return ids[pos]


def open_zip(source):
    if str(source).lower().startswith("http"):
        try:
            from remotezip import RemoteZip
        except ImportError:
            sys.exit("Missing package. Run:  pip install remotezip")
        return RemoteZip(source)
    return zipfile.ZipFile(source)


def member_map(z):
    out = {}
    for name in z.namelist():
        if "__MACOSX" in name:
            continue
        m = ID_RE.search(name)
        if m:
            out[int(m.group(1))] = name
    return out


def fetch_from_zip(source, frame_ids, out_dir, label):
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nOpening {label} zip: {source}")
    z = open_zip(source)
    members = member_map(z)
    print(f"  zip lists {len(members)} images (ids {min(members)}..{max(members)})")
    missing = [i for i in frame_ids if i not in members]
    if missing:
        print(f"  WARNING: {len(missing)} wanted frame ids are not in the zip "
              f"(first few: {missing[:5]})")
    paths = {}
    t0, done = time.time(), 0
    wanted = [i for i in frame_ids if i in members]
    for n, fid in enumerate(wanted, 1):
        target = out_dir / f"{fid:06d}.jpg"
        paths[fid] = target
        have = target.exists() and target.stat().st_size > 0
        for attempt in range(0 if have else 6):
            try:
                data = z.read(members[fid])
                target.write_bytes(data)
                done += 1
                break
            except Exception as e:  # network hiccup, rate limit, etc.
                wait = 2 ** (attempt + 1)
                print(f"  frame {fid}: {type(e).__name__}: {e}  retrying in {wait}s")
                time.sleep(wait)
                if attempt == 5:
                    print(f"  giving up on frame {fid} for now (re-run to retry)")
        if n % 100 == 0 or n == len(wanted):
            print(f"  {label}: {n}/{len(wanted)} checked, {done} newly downloaded, "
                  f"{time.time() - t0:.0f}s elapsed")
    z.close()
    return {fid: p for fid, p in paths.items() if p.exists() and p.stat().st_size > 0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default="./raw_subset")
    ap.add_argument("--meta-dir", default="./data/hazards_robots/metadata/metadata")
    ap.add_argument("--val-dir", default="./data/hazards_robots/validation_set/validation_set")
    ap.add_argument("--train-source", default=TRAIN_URL)
    ap.add_argument("--test-source", default=TEST_URL)
    ap.add_argument("--train-per-env", type=int, default=200)
    ap.add_argument("--val-per-env", type=int, default=150)
    ap.add_argument("--test-stride", type=int, default=25)
    ap.add_argument("--rare-stride", type=int, default=4)
    ap.add_argument("--plan-only", action="store_true")
    a = ap.parse_args()

    meta = Path(a.meta_dir)
    dest = Path(a.dest)
    with open(meta / "envs_mapping.txt") as f:
        env_names = {v: k for k, v in json.load(f).items()}
    with open(meta / "labels_mapping.txt") as f:
        label_names = {v: k for k, v in json.load(f).items()}

    tr = pd.read_csv(meta / "training_set_frames_envs.csv")
    va = pd.read_csv(meta / "validation_set_frames_envs.csv")
    te_env = pd.read_csv(meta / "test_set_frames_envs.csv")
    te_lab = pd.read_csv(meta / "test_frames_labels.csv")
    te = te_env.merge(te_lab, on="frame_id")
    if len(te) != len(te_env) or len(te) != len(te_lab):
        sys.exit("test env and label CSVs do not line up. Stopping.")

    train_ids = {e: evenly_spaced(tr.loc[tr.env == e, "frame_id"], a.train_per_env)
                 for e in sorted(env_names)}
    val_ids = {e: evenly_spaced(va.loc[va.env == e, "frame_id"], a.val_per_env)
               for e in sorted(env_names)}

    counts = te.loc[te.label != 0, "label"].value_counts()
    rare = sorted(int(c) for c, n in counts.items() if n <= RARE_MAX_FRAMES)
    base = te.index[(te.index % a.test_stride) == 0]
    dense = te.index[te.label.isin(rare) & ((te.index % a.rare_stride) == 0)]
    test_rows = te.loc[sorted(set(base) | set(dense))]
    test_ids = test_rows.frame_id.tolist()

    print("=== Plan ===")
    print(f"train: {sum(len(v) for v in train_ids.values())} frames "
          f"({', '.join(f'{env_names[e]} {len(v)}' for e, v in train_ids.items())})")
    print(f"val  : {sum(len(v) for v in val_ids.values())} frames "
          f"({', '.join(f'{env_names[e]} {len(v)}' for e, v in val_ids.items())})")
    print(f"test : {len(test_ids)} frames (stride {a.test_stride}, rare classes "
          f"{[label_names[c] for c in rare]} every {a.rare_stride}th)")
    kept = test_rows.label.map(lambda c: label_names[int(c)]).value_counts()
    print("test frames kept per label:", {k: int(v) for k, v in kept.items()})
    total = sum(len(v) for v in train_ids.values()) + sum(len(v) for v in val_ids.values()) + len(test_ids)
    print(f"total about {total} images, roughly {total * 0.07 / 1000:.1f} GB at ~70 KB each")
    if a.plan_only:
        return

    dest.mkdir(parents=True, exist_ok=True)
    rows = []

    val_files = {}
    for p in Path(a.val_dir).glob("*"):
        m = ID_RE.search(p.name)
        if m:
            val_files[int(m.group(1))] = p
    (dest / "val").mkdir(exist_ok=True)
    for e, ids in val_ids.items():
        for fid in ids:
            src = val_files.get(int(fid))
            if src is None:
                print(f"  validation frame {fid} not found locally, skipping")
                continue
            target = dest / "val" / f"{int(fid):06d}.jpg"
            if not target.exists():
                shutil.copyfile(src, target)
            rows.append({"split": "val", "frame_id": int(fid), "env": env_names[e],
                         "label": 0, "path": str(target.relative_to(dest))})
    print(f"\nvalidation: {sum(1 for r in rows if r['split'] == 'val')} images ready")

    all_train = [int(i) for v in train_ids.values() for i in v]
    got = fetch_from_zip(a.train_source, all_train, dest / "train", "train")
    tr_env_of = dict(zip(tr.frame_id, tr.env))
    for fid, p in got.items():
        rows.append({"split": "train", "frame_id": fid, "env": env_names[tr_env_of[fid]],
                     "label": 0, "path": str(p.relative_to(dest))})

    got = fetch_from_zip(a.test_source, [int(i) for i in test_ids], dest / "test", "test")
    t = test_rows.set_index("frame_id")
    for fid, p in got.items():
        rows.append({"split": "test", "frame_id": fid, "env": env_names[int(t.loc[fid, "env"])],
                     "label": int(t.loc[fid, "label"]), "path": str(p.relative_to(dest))})

    man = pd.DataFrame(rows)
    man.to_csv(dest / "manifest.csv", index=False)
    print("\n=== Done ===")
    print(man.groupby("split").size().to_string())
    print(f"Manifest: {dest / 'manifest.csv'}")
    print("If any split is short of the plan, just re-run the same command: it resumes.")


if __name__ == "__main__":
    main()