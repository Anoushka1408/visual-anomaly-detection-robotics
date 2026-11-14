"""Prepare non-overlapping sequence windows; existing command remains supported."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.artifacts import write_csv
from experiments.downloads import TEST_URL, fetch_from_zip
from experiments.planning import plan_sequences
from experiments.sequences import validate_sequences


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dest", type=Path, default=Path("./raw_subset"))
    ap.add_argument("--meta-dir", type=Path, default=Path("./data/hazards_robots/metadata/metadata"))
    ap.add_argument("--source", default=TEST_URL)
    ap.add_argument("--windows", type=int, default=10)
    ap.add_argument("--normal-windows", type=int, default=12)
    ap.add_argument("--pre", type=int, default=150)
    ap.add_argument("--post", type=int, default=300)
    ap.add_argument("--min-hazard", type=int, default=100)
    ap.add_argument("--step", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plan-only", action="store_true")
    a = ap.parse_args()
    man = plan_sequences(a.meta_dir, a.windows, a.normal_windows, a.pre,
                         a.post, a.min_hazard, a.step, a.seed)
    validate_sequences(man, a.step)
    missing = [int(r.frame_id) for r in man.itertuples()
               if not (a.dest / r.path).is_file() or not (a.dest / r.path).stat().st_size]
    print(f"{man.window.nunique()} non-overlapping windows, {len(man)} frames, "
          f"{len(missing)} missing from seq/")
    if a.plan_only:
        return
    if missing:
        got = fetch_from_zip(a.source, missing, a.dest / "seq", "sequence")
        if len(got) != len(missing):
            raise SystemExit("Incomplete download; rerun to resume. Existing manifest preserved.")
    write_csv(a.dest / "seq_manifest.csv", man)
    print(f"Saved complete manifest: {a.dest / 'seq_manifest.csv'}")


if __name__ == "__main__":
    main()
