"""Resumable extraction from local or remote dataset archives."""

import re
import sys
import time
import zipfile

TEST_URL = "https://zenodo.org/records/7859211/files/test_set.zip?download=1"
TRAIN_URL = "https://zenodo.org/records/7859211/files/training_set.zip?download=1"
ID_RE = re.compile(r"(\d+)_\d+_\d+\.jpe?g$", re.IGNORECASE)


def open_zip(source):
    if str(source).lower().startswith("http"):
        try:
            from remotezip import RemoteZip
        except ImportError:
            sys.exit("Missing package. Run:  pip install remotezip")
        from requests import Session
        from requests.adapters import HTTPAdapter
        from urllib3.util.retry import Retry

        session = Session()
        retries = Retry(
            total=4,
            connect=4,
            read=4,
            status=4,
            backoff_factor=15,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["GET", "HEAD"],
            respect_retry_after_header=True,
        )
        adapter = HTTPAdapter(max_retries=retries)
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        print(
            "Opening remote archive (temporary server errors retry automatically)",
            flush=True,
        )
        try:
            return RemoteZip(source, session=session, timeout=120)
        except Exception:
            session.close()
            raise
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
    """Fetch absent images atomically, retaining successful downloads on interruption."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = sorted(set(int(fid) for fid in frame_ids))
    paths = {fid: out_dir / f"{fid:06d}.jpg" for fid in ids}
    have = {
        fid: path
        for fid, path in paths.items()
        if path.is_file() and path.stat().st_size
    }
    pending = [fid for fid in ids if fid not in have]
    if not pending:
        return have
    print(f"Opening {label} archive; {len(pending)} missing images", flush=True)
    with open_zip(source) as archive:
        members = member_map(archive)
        for index, fid in enumerate(pending, 1):
            if fid not in members:
                print(f"Frame {fid} is absent from archive", flush=True)
                continue
            target = paths[fid]
            temporary = target.with_suffix(".jpg.tmp")
            for attempt in range(4):
                try:
                    data = archive.read(members[fid])
                    if not data:
                        raise ValueError("Empty archive member")
                    temporary.write_bytes(data)
                    temporary.replace(target)
                    have[fid] = target
                    break
                except Exception as error:
                    if attempt == 3:
                        print(
                            f"Frame {fid} failed: {error}. Rerun to retry.", flush=True
                        )
                    else:
                        time.sleep(2 ** (attempt + 1))
            if index % 50 == 0 or index == len(pending):
                print(f"{label}: {index}/{len(pending)} checked", flush=True)
    return have
