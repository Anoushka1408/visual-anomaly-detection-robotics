"""Bounded, resumable sampling of the original Corridors/Factory/Tunnel release."""

import argparse
import io
import re
import time
import zlib
import threading
import struct
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.runtime import sha256, write_csv, write_json
from experiments.downloads import open_zip

SCENARIOS = ("Corridors", "Factory", "Tunnel")


def plan_scenario(
    names, labels, scenario, train_count=600, val_count=200, test_stride=25
):
    if scenario not in SCENARIOS or min(train_count, val_count, test_stride) < 1:
        raise ValueError("Invalid scenario or sample sizes")
    if not {"frame_id", "label"}.issubset(labels) or labels.frame_id.duplicated().any():
        raise ValueError("Labels must have unique frame IDs")
    if labels[["frame_id", "label"]].isna().any().any():
        raise ValueError("Missing labels")
    label_map = labels.set_index("frame_id").label.to_dict()
    rows = []
    for split, archive_split in (
        ("train", "train_set"),
        ("val", "validation_set"),
        ("test", "test_set"),
    ):
        if scenario != "Corridors" and split != "test":
            continue  # target-scenario data must never fit the source memory/threshold
        pattern = re.compile(
            rf"^{scenario} v1[.]0/s1_frames/{archive_split}/(\d+)_512_512[.]jpg$"
        )
        candidates = sorted(
            (int(m.group(1)), name) for name in names if (m := pattern.match(name))
        )
        if not candidates or len({fid for fid, _ in candidates}) != len(candidates):
            raise ValueError(f"Missing or duplicate {scenario}/{split} images")
        if split == "test":
            if set(fid for fid, _ in candidates) != set(label_map):
                raise ValueError(
                    f"{scenario}: test labels do not match archive frame IDs"
                )
            selected = candidates[::test_stride]
        else:
            count = min(len(candidates), train_count if split == "train" else val_count)
            positions = np.unique(
                np.linspace(0, len(candidates) - 1, count).round().astype(int)
            )
            selected = [candidates[i] for i in positions]
        for fid, member in selected:
            rows.append(
                dict(
                    scenario=scenario,
                    split=split,
                    source_frame_id=fid,
                    label=int(label_map[fid]) if split == "test" else 0,
                    member=member,
                    path=f"{scenario}/{split}/{fid:06d}.jpg",
                )
            )
    return pd.DataFrame(rows)


S8_COUNTS = {"train": 25844, "val": 2040, "test": 17971}
S8_URL = "https://zenodo.org/records/7035788/files/Corridors%20v1.0.zip?download=1"


def s8_plan(infos, labels, scale=8):
    if scale not in (1, 8):
        raise ValueError("Supported scales are 1 and 8")
    pixels = 512 // scale
    if not {"frame_id", "label"}.issubset(labels) or labels.frame_id.duplicated().any():
        raise ValueError("Missing or duplicate labels")
    if labels[["frame_id", "label"]].isna().any().any():
        raise ValueError("Missing labels")
    label_map = labels.set_index("frame_id").label.to_dict()
    splits = {"train_set": "train", "validation_set": "val", "test_set": "test"}
    rows = []
    for info in infos:
        match = re.fullmatch(
            rf"Corridors v1[.]0/s{scale}_frames/(train_set|validation_set|test_set)/(\d+)_{pixels}_{pixels}[.]jpg",
            info.filename,
        )
        if not match:
            continue
        split, fid = splits[match[1]], int(match[2])
        if split == "test" and fid not in label_map:
            raise ValueError("Missing test label")
        rows.append(
            dict(
                scenario="Corridors",
                split=split,
                source_frame_id=fid,
                label=int(label_map[fid]) if split == "test" else 0,
                member=info.filename,
                path=f"{split}/{fid:06d}.jpg",
            )
        )
    frame = pd.DataFrame(rows)
    if frame.empty or frame.duplicated(["split", "source_frame_id"]).any():
        raise ValueError("Missing or duplicate S8 frames")
    if set(frame.loc[frame.split == "test", "source_frame_id"]) != set(label_map):
        raise ValueError("Test frames and labels differ")
    frame = frame.sort_values(["split", "source_frame_id"]).reset_index(drop=True)
    frame.insert(0, "frame_id", np.arange(len(frame)))
    return frame


def unpack_member(block, offset, info):
    header = struct.unpack_from("<IHHHHHIIIHH", block, offset)
    if header[0] != 0x04034B50 or header[2] & 1 or header[3] != info.compress_type:
        raise ValueError("Unsupported ZIP member header")
    start = offset + 30
    if block[start : start + header[9]].decode("utf-8") != info.filename:
        raise ValueError("ZIP member name differs")
    start += header[9] + header[10]
    raw = block[start : start + info.compress_size]
    if info.compress_type == 8:
        raw = zlib.decompress(raw, -15)
    elif info.compress_type != 0:
        raise ValueError("Unsupported ZIP compression")
    if len(raw) != info.file_size or zlib.crc32(raw) != info.CRC:
        raise ValueError("ZIP member checksum mismatch")
    return raw


def fetch_range(url, first, last):
    for attempt in range(4):
        try:
            request = Request(
                url + f"&range_start={first}&range_end={last}",
                headers={
                    "Range": f"bytes={first}-{last}",
                    "Accept-Encoding": "identity",
                },
            )
            with urlopen(request, timeout=120) as response:
                if response.status != 206 or not response.headers.get(
                    "Content-Range", ""
                ).startswith(f"bytes {first}-{last}/"):
                    raise ValueError("Server did not honor requested byte range")
                data = response.read(last - first + 2)
            if len(data) != last - first + 1:
                raise ValueError("Incomplete byte range")
            return data
        except HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == 3:
                raise
            retry = error.headers.get("Retry-After", "60")
            try:
                delay = max(60, float(retry))
            except ValueError:
                delay = 60
            print(
                f"Temporary dataset server error; waiting {delay:g}s before retry",
                flush=True,
            )
            time.sleep(delay)
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def prepare_s8(dest, scale=8):
    dest.mkdir(parents=True, exist_ok=True)
    with open_zip(S8_URL) as archive:
        infos = sorted(archive.infolist(), key=lambda info: info.header_offset)
        labels = archive.read("Corridors v1.0/frames_labels.csv")
        frame = s8_plan(infos, pd.read_csv(io.BytesIO(labels)), scale)
        if frame.groupby("split").size().to_dict() != S8_COUNTS:
            raise ValueError("Archive does not match published S8 split counts")
        if scale == 1:
            frame = frame[frame.split != "train"].reset_index(drop=True)
        by_name = {info.filename: info for info in infos}
    pending = []
    for row in frame.itertuples():
        info = by_name[row.member]
        target = dest / row.path
        raw = target.read_bytes() if target.exists() else b""
        if len(raw) != info.file_size or zlib.crc32(raw) != info.CRC:
            pending.append((info, target))
    pending.sort(key=lambda item: item[0].header_offset)
    groups = []
    for item in pending:
        info = item[0]
        # Local headers can contain up to 65535 bytes each of name and extra data.
        end = (
            info.header_offset
            + 30
            + len(info.filename.encode())
            + 65535
            + info.compress_size
        )
        if not groups or end - groups[-1][0][0].header_offset > 4 * 1024 * 1024:
            groups.append([])
        groups[-1].append(item)
    print(
        f"S{scale}: {len(pending)} missing images in {len(groups)} range requests",
        flush=True,
    )
    for number, group in enumerate(groups, 1):
        first = group[0][0].header_offset
        info = group[-1][0]
        # Read the last header first to get its exact extra-field length.
        header = fetch_range(S8_URL, info.header_offset, info.header_offset + 29)
        fields = struct.unpack("<IHHHHHIIIHH", header)
        last = info.header_offset + 30 + fields[9] + fields[10] + info.compress_size - 1
        block = fetch_range(S8_URL, first, last)
        for info, target in group:
            raw = unpack_member(block, info.header_offset - first, info)
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(".tmp")
            temporary.write_bytes(raw)
            temporary.replace(target)
        print(f"S{scale} ranges: {number}/{len(groups)} verified", flush=True)
    (dest / "labels.csv").write_bytes(labels)
    frame["sha256"] = [sha256(dest / path) for path in frame.path]
    write_csv(dest / "manifest.csv", frame)
    write_json(
        dest / "provenance.json",
        dict(
            status="complete",
            source=S8_URL,
            scale=f"original archived S{scale} JPEG",
            counts=frame.groupby("split").size().to_dict(),
            manifest_sha256=sha256(dest / "manifest.csv"),
            labels_sha256=sha256(dest / "labels.csv"),
            verification="ZIP CRC and local SHA256",
            recording_independence="not established",
        ),
    )


def expansion_plan(base, available, count=2400):
    """Nested normal-only selection; never derive candidates from evaluation rows."""
    original = base[(base.scenario == "Corridors") & (base.split == "train")].copy()
    pool = available[
        (available.scenario == "Corridors")
        & (available.split == "train")
        & (available.label == 0)
    ].copy()
    if len(original) != 600 or (original.label != 0).any() or count not in (1200, 2400):
        raise ValueError(
            "Expansion requires the original 600 normal images and budget 1200 or 2400"
        )
    if (
        original.source_frame_id.duplicated().any()
        or pool.source_frame_id.duplicated().any()
    ):
        raise ValueError("Duplicate training IDs")
    if not set(original.source_frame_id).issubset(set(pool.source_frame_id)):
        raise ValueError("Original training identities missing")
    heldout = set(available[available.split != "train"].sha256)
    eligible = (
        pool[
            ~pool.source_frame_id.isin(original.source_frame_id)
            & ~pool.sha256.isin(heldout)
        ]
        .sort_values("source_frame_id")
        .drop_duplicates("sha256")
    )
    if len(eligible) < 1800:
        raise ValueError("Insufficient unique normal candidates")
    extra = eligible.iloc[np.linspace(0, len(eligible) - 1, 1800, dtype=int)].copy()
    first = set(
        extra.iloc[np.linspace(0, len(extra) - 1, 600, dtype=int)].source_frame_id
    )
    original["minimum_budget"] = 600
    extra["minimum_budget"] = [
        1200 if int(v) in first else 2400 for v in extra.source_frame_id
    ]
    extra["member"] = [
        f"Corridors v1.0/s1_frames/train_set/{int(v):06d}_512_512.jpg"
        for v in extra.source_frame_id
    ]
    extra["path"] = [f"Corridors/train/{int(v):06d}.jpg" for v in extra.source_frame_id]
    extra["sha256"] = ""  # 64px hashes must never masquerade as original 512px hashes.
    result = pd.concat([original, extra], ignore_index=True)
    result = (
        result[result.minimum_budget <= count]
        .sort_values(["minimum_budget", "source_frame_id"])
        .reset_index(drop=True)
    )
    result["frame_id"] = np.arange(len(result))
    return result


def prepare_expansion(dest, available_root, count, plan_only):
    base = pd.read_csv(dest / "manifest.csv")
    available = pd.read_csv(available_root / "manifest.csv")
    plan = expansion_plan(base, available, count)
    write_csv(dest / "training_expansion_plan.csv", plan)
    write_json(
        dest / "training_expansion_protocol.json",
        dict(
            budgets=[600, 1200, 2400],
            planned_count=count,
            selection="Original 600 plus nested evenly spaced normal training IDs; low-resolution content screened against evaluation",
            base_manifest_sha256=sha256(dest / "manifest.csv"),
            pool_manifest_sha256=sha256(available_root / "manifest.csv"),
            source=S8_URL,
            status="planned_not_fitted",
            scope="Original 512px training data only; validation/test unchanged; retrospective",
        ),
    )
    if plan_only:
        print(
            f"Planned {len(plan)} training images; {len(plan) - 600} additional original 512px files required"
        )
        return
    with open_zip(S8_URL) as archive:
        infos = {row.member: archive.getinfo(row.member) for row in plan.itertuples()}

    def fetch(row):
        target = (dest / row.path).resolve()
        if not target.is_relative_to(dest.resolve()):
            raise ValueError("Unsafe image path")
        info = infos[row.member]
        raw = target.read_bytes() if target.exists() else b""
        if len(raw) != info.file_size or zlib.crc32(raw) != info.CRC:
            # Bound the local extra field by ZIP's uint16 maximum; verify name and CRC.
            end = (
                info.header_offset
                + 30
                + len(info.filename.encode())
                + 65535
                + info.compress_size
                - 1
            )
            time.sleep(
                1.5
            )  # Keep selected-image requests modest; honour server retry delays.
            raw = unpack_member(fetch_range(S8_URL, info.header_offset, end), 0, info)
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(".tmp")
            tmp.write_bytes(raw)
            tmp.replace(target)
        digest = sha256(target)
        if row.minimum_budget == 600 and digest != row.sha256:
            raise ValueError("Original training image changed")
        return digest

    hashes = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        for i, digest in enumerate(pool.map(fetch, plan.itertuples()), 1):
            hashes.append(digest)
            if i % 50 == 0:
                print(f"Verified original training images {i}/{len(plan)}", flush=True)
    plan["sha256"] = hashes
    if plan.sha256.duplicated().any():
        raise ValueError("Duplicate training content: review before fitting")
    write_csv(dest / "training_expansion.csv", plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path("data/robot/original_512"))
    parser.add_argument("--test-stride", type=int, default=25)
    parser.add_argument("--train-count", type=int, default=600)
    parser.add_argument("--val-count", type=int, default=200)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--plan-only", action="store_true")
    scale_mode = parser.add_mutually_exclusive_group()
    scale_mode.add_argument("--corridors-s8", action="store_true")
    scale_mode.add_argument(
        "--corridors-s1-eval",
        action="store_true",
        help="All original Corridors validation/test images at 512px",
    )
    scale_mode.add_argument(
        "--expand-training",
        action="store_true",
        help="Prepare nested 600/1200/2400 normal original training images",
    )
    parser.add_argument(
        "--available-root", type=Path, default=Path("data/robot/original_64")
    )
    args = parser.parse_args()
    if args.expand_training:
        prepare_expansion(
            args.dest, args.available_root, args.train_count, args.plan_only
        )
        return
    if args.corridors_s8 or args.corridors_s1_eval:
        if (
            args.plan_only
            or args.dest.resolve() == Path("data/robot/original_512").resolve()
        ):
            parser.error(
                "S8 requires a separate --dest and does not support --plan-only"
            )
        prepare_s8(args.dest, 1 if args.corridors_s1_eval else 8)
        return
    if not 1 <= args.workers <= 8:
        parser.error("workers must be between 1 and 8")
    if min(args.test_stride, args.train_count, args.val_count) < 1:
        parser.error("Counts and stride must be positive")
    args.dest.mkdir(parents=True, exist_ok=True)
    frames, sources = [], {}
    for scenario in SCENARIOS:
        url = (
            f"https://zenodo.org/records/7035788/files/{scenario}%20v1.0.zip?download=1"
        )
        print(f"Opening {scenario} archive index", flush=True)
        with open_zip(url) as archive:
            raw_labels = archive.read(f"{scenario} v1.0/frames_labels.csv")
            label_path = args.dest / f"{scenario}_labels.csv"
            label_path.write_bytes(raw_labels)
            plan = plan_scenario(
                archive.namelist(),
                pd.read_csv(io.BytesIO(raw_labels)),
                scenario,
                args.train_count,
                args.val_count,
                args.test_stride,
            )
            sources[scenario] = {
                "url": url,
                "labels_sha256": sha256(label_path),
                "selected_frames": len(plan),
            }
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
                                if (
                                    len(data) != info.file_size
                                    or zlib.crc32(data) != info.CRC
                                ):
                                    raise ValueError("Archive-member checksum mismatch")
                                target.parent.mkdir(parents=True, exist_ok=True)
                                temporary = target.with_suffix(".tmp")
                                temporary.write_bytes(data)
                                temporary.replace(target)
                                break
                            except Exception:
                                if attempt == 3:
                                    raise
                                time.sleep(2**attempt)
                    return sha256(target)

                hashes = []
                try:
                    with ThreadPoolExecutor(max_workers=args.workers) as pool:
                        for i, digest in enumerate(
                            pool.map(download, plan.itertuples()), 1
                        ):
                            hashes.append(digest)
                            if i % 100 == 0 or i == len(plan):
                                print(
                                    f"{scenario}: {i}/{len(plan)} verified", flush=True
                                )
                finally:
                    for client in clients:
                        client.close()
                plan["sha256"] = hashes
            frames.append(plan)
    combined = pd.concat(frames, ignore_index=True)
    # Global numeric score-cache key, separate from original split-local frame IDs.
    combined.insert(0, "frame_id", np.arange(len(combined)))
    write_csv(args.dest / ("plan.csv" if args.plan_only else "manifest.csv"), combined)
    write_json(
        args.dest / "provenance.json",
        {
            "sources": sources,
            "release": "7035788 v1.0",
            "test_stride": args.test_stride,
            "train_count": args.train_count,
            "val_count": args.val_count,
            "status": "planned" if args.plan_only else "downloaded_and_crc_verified",
            "scope": "Deterministic subset, not a full-test reproduction of published baseline.",
            "recording_independence": "Not established by archive split names.",
        },
    )


if __name__ == "__main__":
    main()
