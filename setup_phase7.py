"""
Installer for the streaming state machine batch. Run from the project root:
    python setup_phase7.py
Adds app/fsm.py (shared state machine), scripts/fetch_sequences.py, scripts/phase7_stream_fsm.py
and tests/test_fsm.py. Does not touch app/config.json or your results.
"""
from pathlib import Path

FILES = {}

FILES['app/fsm.py'] = r'''"""
Streaming Normal / Caution / Halt state machine with persistence (hysteresis).

A single noisy frame should not stop a robot, and one clean frame should not release a stop.
  caution_frames  consecutive frames at or above the Caution threshold to ENTER Caution
  halt_frames     consecutive frames at or above the Halt threshold to ENTER Halt
  release_frames  consecutive frames below a state's threshold to LEAVE that state
With all three set to 1 it is the plain per-frame rule.
"""
NORMAL, CAUTION, HALT = "NORMAL", "CAUTION", "HALT"


class StreamFSM:
    def __init__(self, caution, halt, caution_frames=1, halt_frames=1, release_frames=1):
        self.t1, self.t2 = caution, halt
        self.kc, self.kh, self.m = caution_frames, halt_frames, release_frames
        self.reset()

    def reset(self):
        self.state = NORMAL
        self.frames = 0
        self._above1 = self._above2 = self._below1 = self._below2 = 0

    def update(self, score):
        above1, above2 = score >= self.t1, score >= self.t2
        self._above1 = self._above1 + 1 if above1 else 0
        self._above2 = self._above2 + 1 if above2 else 0
        self._below1 = 0 if above1 else self._below1 + 1
        self._below2 = 0 if above2 else self._below2 + 1
        if self.state == NORMAL:
            if self._above2 >= self.kh:
                self.state = HALT
            elif self._above1 >= self.kc:
                self.state = CAUTION
        elif self.state == CAUTION:
            if self._above2 >= self.kh:
                self.state = HALT
            elif self._below1 >= self.m:
                self.state = NORMAL
        else:  # HALT
            if self._below2 >= self.m:
                self.state = CAUTION if above1 else NORMAL
        self.frames += 1
        return self.state

    def run(self, scores):
        return [self.update(s) for s in scores]
'''

FILES['scripts/fetch_sequences.py'] = r'''"""
Download windows of CONSECUTIVE test frames (every --step-th frame) for the streaming
state machine experiment:
  hazard windows : --pre frames of normal driving, then the hazard onset, then --post frames
                   (the preceding normal stretch must be in the same environment)
  normal windows : normal driving only, used to count false Halts
Frames are read straight from the test zip on Zenodo (resumable, like fetch_raw_subset.py).

Usage:
    python scripts/fetch_sequences.py --dest C:\\hazards_raw_subset --plan-only
    python scripts/fetch_sequences.py --dest C:\\hazards_raw_subset
Writes <dest>/seq/*.jpg and <dest>/seq_manifest.csv
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_raw_subset import TEST_URL, fetch_from_zip  # noqa: E402


def run_bounds(L, E):
    change = np.r_[True, (L[1:] != L[:-1]) | (E[1:] != E[:-1])]
    starts = np.flatnonzero(change)
    return starts, np.r_[starts[1:], len(L)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default="./raw_subset")
    ap.add_argument("--meta-dir", default="./data/hazards_robots/metadata/metadata")
    ap.add_argument("--source", default=TEST_URL)
    ap.add_argument("--windows", type=int, default=10, help="hazard-onset windows")
    ap.add_argument("--normal-windows", type=int, default=12)
    ap.add_argument("--pre", type=int, default=150, help="frames before the onset")
    ap.add_argument("--post", type=int, default=300, help="frames from the onset onwards")
    ap.add_argument("--min-hazard", type=int, default=100)
    ap.add_argument("--step", type=int, default=3, help="keep every step-th frame")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plan-only", action="store_true")
    a = ap.parse_args()
    if a.pre % a.step:
        sys.exit("--pre must be a multiple of --step")
    meta, dest = Path(a.meta_dir), Path(a.dest)

    lab = pd.read_csv(meta / "test_frames_labels.csv").sort_values("frame_id")
    env = pd.read_csv(meta / "test_set_frames_envs.csv").sort_values("frame_id")
    L, E = lab.label.values, env.env.values
    if len(L) != len(E):
        sys.exit("label and environment files differ in length")
    with open(meta / "envs_mapping.txt") as f:
        env_names = {v: k for k, v in json.load(f).items()}
    with open(meta / "labels_mapping.txt") as f:
        label_names = {v: k for k, v in json.load(f).items()}
    starts, ends = run_bounds(L, E)
    rng = np.random.default_rng(a.seed)

    onsets = []
    for i in range(1, len(starts)):
        s, e, ps, pe = starts[i], ends[i], starts[i - 1], ends[i - 1]
        if (L[s] != 0 and L[ps] == 0 and E[ps] == E[s] and (pe - ps) >= a.pre
                and (e - s) >= a.min_hazard and s + a.post <= len(L)):
            onsets.append((int(s), int(L[s])))
    by_class = {}
    for o in onsets:
        by_class.setdefault(o[1], []).append(o)
    for v in by_class.values():
        rng.shuffle(v)
    order = list(by_class)
    rng.shuffle(order)
    chosen = []
    while len(chosen) < a.windows and any(by_class.values()):
        for c in order:
            if by_class[c] and len(chosen) < a.windows:
                chosen.append(by_class[c].pop())

    normal_runs = [(int(s), int(e)) for s, e, l in zip(starts, ends, L[starts])
                   if l == 0 and (e - s) >= a.pre + a.post]
    rng.shuffle(normal_runs)
    normal_pick = []
    for s, e in normal_runs[:a.normal_windows]:
        normal_pick.append(int(rng.integers(s, e - (a.pre + a.post) + 1)))

    windows = []
    for k, (onset, c) in enumerate(chosen):
        windows.append({"window": f"H{k:02d}", "kind": "hazard", "onset_t": a.pre // a.step,
                        "ids": onset + np.arange(-a.pre, a.post, a.step)})
    for k, s0 in enumerate(normal_pick):
        windows.append({"window": f"N{k:02d}", "kind": "normal", "onset_t": -1,
                        "ids": s0 + np.arange(0, a.pre + a.post, a.step)})
    all_ids = sorted({int(i) for w in windows for i in w["ids"]})

    print("=== Plan ===")
    print(f"{len(onsets)} usable hazard onsets in the test sequence "
          f"({len(by_class)} classes); {len(normal_runs)} long normal runs")
    for (onset, c) in chosen:
        print(f"  hazard window: {label_names[c]:>14} onset at frame {onset} ({env_names[int(E[onset])]})")
    print(f"  {len(normal_pick)} normal windows")
    print(f"{len(all_ids)} frames to fetch, roughly {len(all_ids) * 0.75 / 60:.0f} minutes at the speed seen earlier")
    if a.plan_only:
        return

    got = fetch_from_zip(a.source, all_ids, dest / "seq", "sequence")
    rows = []
    for w in windows:
        for t, fid in enumerate(w["ids"]):
            fid = int(fid)
            if fid in got:
                rows.append({"window": w["window"], "kind": w["kind"], "t": t, "frame_id": fid,
                             "label": int(L[fid]), "env": env_names[int(E[fid])],
                             "onset_t": w["onset_t"], "path": str(got[fid].relative_to(dest))})
    man = pd.DataFrame(rows)
    man.to_csv(dest / "seq_manifest.csv", index=False)
    print(f"\nWrote {dest / 'seq_manifest.csv'}: {len(man)} frames in {man.window.nunique()} windows")
    short = man.groupby("window").size()
    if (short < short.max()).any():
        print("Some windows are missing frames; re-run the same command to resume.")


if __name__ == "__main__":
    main()
'''

FILES['scripts/phase7_stream_fsm.py'] = r'''"""
Phase 7: does requiring several consecutive frames make the Normal / Caution / Halt
controller better than the plain per-frame rule?

Input : <dest>/seq_manifest.csv written by fetch_sequences.py (consecutive test frames,
        every --step-th frame, in hazard-onset windows and normal-driving windows).
Steps : 1. score every frame with the saved PatchCore checkpoint (cached afterwards)
        2. simulate app/fsm.py for a grid of (caution_frames, halt_frames, release_frames)
        3. compare with the per-frame rule (1, 1, 1)
Measured per setting
  halt_detect / caution_detect   share of hazard onsets that reach Halt / Caution while the
                                 hazard is labelled present
  median delays                  from the labelled onset to the first Caution / Halt, in seconds
  false_halt_per_1000            Halt episodes that START on a normal frame, per 1000 normal frames
  halt_dropouts_per_onset        times the state falls out of Halt while the hazard is still present
                                 (stop/go flicker), averaged over hazard onsets
  normal_in_halt_%               normal frames spent in Halt (includes being stuck after a hazard)
Selection rule: among settings that keep halt_detect within --max-detect-loss of the
per-frame rule and median Halt delay <= --delay-cap-s, pick the fewest false Halts, then
the fewest Halt dropouts (stability), then the fewest needless Caution frames, then the
shortest delay.
Windows are split into two halves; settings chosen on one half are reported on the other
(both directions) so the numbers are not just fitted to the data.

Frame rate: --fps defaults to 30, taken from a related paper by the dataset authors
(arXiv 2209.10995). Check data/hazards_robots/README.md. Delays use fps / step.

Usage:
    python scripts/phase7_stream_fsm.py --dest C:\\hazards_raw_subset --ckpt <model.ckpt> --smoke
    python scripts/phase7_stream_fsm.py --dest C:\\hazards_raw_subset --ckpt <model.ckpt>
    ... add --reuse to skip scoring, --write to store the chosen setting in app/config.json
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from app.fsm import StreamFSM  # noqa: E402
from phase4_patchcore_raw import make_loader  # noqa: E402

RESULTS_DIR = Path("./results")
CONFIG_PATH = ROOT / "app" / "config.json"
KC, KH, MM = [1, 2, 3, 5], [1, 2, 3, 5, 8], [1, 3, 5, 10]
LETTER = {"NORMAL": "n", "CAUTION": "c", "HALT": "H"}


def score_frames(dest, man, ckpt, batch, workers):
    from anomalib.engine import Engine
    from anomalib.models import Patchcore
    model = Patchcore(pre_trained=True, post_processor=False, evaluator=False, visualizer=False)
    engine = Engine(default_root_dir=str(dest / "patchcore_run_seq"))
    uniq = man.drop_duplicates("frame_id")
    files = [dest / p for p in uniq.path]
    print(f"Scoring {len(files)} frames with the saved checkpoint...")
    preds = engine.predict(model=model, dataloaders=make_loader(files, batch, workers), ckpt_path=ckpt)
    out = {}
    for b in preds:
        for path, s in zip(b.image_path, b.pred_score.reshape(-1).tolist()):
            out[int(Path(path).stem)] = float(s)
    return out


def simulate(windows, t1, t2, kc, kh, m):
    onsets = c_hits = h_hits = dropouts = 0
    c_del, h_del = [], []
    normal = n_halt = n_caut = false_eps = 0
    for w in windows:
        fsm = StreamFSM(t1, t2, kc, kh, m)
        haz = w["label"].to_numpy() != 0
        states = fsm.run(w["score"].to_numpy())
        prev = "NORMAL"
        for i, st in enumerate(states):
            if not haz[i]:
                normal += 1
                n_halt += st == "HALT"
                n_caut += st == "CAUTION"
                false_eps += st == "HALT" and prev != "HALT"
            prev = st
        j = int(w["onset_t"].iloc[0])
        if j >= 0:
            onsets += 1
            end = j
            while end < len(haz) and haz[end]:
                end += 1
            run = states[j:end]
            dropouts += sum(1 for k in range(1, len(run)) if run[k - 1] == "HALT" and run[k] != "HALT")
            fc = next((k for k, st in enumerate(run) if st != "NORMAL"), None)
            fh = next((k for k, st in enumerate(run) if st == "HALT"), None)
            if fc is not None:
                c_hits += 1
                c_del.append(fc)
            if fh is not None:
                h_hits += 1
                h_del.append(fh)
    return {"caution_detect": c_hits / max(onsets, 1), "halt_detect": h_hits / max(onsets, 1),
            "median_caution_delay": float(np.median(c_del)) if c_del else np.nan,
            "median_halt_delay": float(np.median(h_del)) if h_del else np.nan,
            "halt_dropouts_per_onset": dropouts / max(onsets, 1),
            "false_halt_per_1000": 1000 * false_eps / max(normal, 1),
            "normal_in_halt_%": 100 * n_halt / max(normal, 1),
            "normal_in_caution_%": 100 * n_caut / max(normal, 1),
            "onsets": onsets, "normal_frames": normal, "false_halt_episodes": int(false_eps)}


def run_grid(windows, t1, t2):
    rows = []
    for kc, kh, m in itertools.product(KC, KH, MM):
        rows.append({"caution_frames": kc, "halt_frames": kh, "release_frames": m,
                     **simulate(windows, t1, t2, kc, kh, m)})
    return pd.DataFrame(rows)


def ranked(df):
    """Priority order: no false stops, no stop/go flicker, few needless slow-downs
    (differences under 1 percentage point count as ties), then fast reaction."""
    return df.assign(_slow=df["normal_in_caution_%"].round(0)).sort_values(
        ["false_halt_per_1000", "halt_dropouts_per_onset", "_slow", "median_halt_delay", "halt_detect"],
        ascending=[True, True, True, True, False]).drop(columns="_slow")


def choose(grid, delay_cap, max_loss):
    base = grid[(grid.caution_frames == 1) & (grid.halt_frames == 1) & (grid.release_frames == 1)].iloc[0]
    ok = grid[(grid.halt_detect >= base.halt_detect - max_loss) & (grid.median_halt_delay <= delay_cap)]
    if ok.empty:
        return base
    return ranked(ok).iloc[0]


def seconds(frames, step, fps):
    return frames * step / fps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default="./raw_subset")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--step", type=int, default=3, help="same value used in fetch_sequences")
    ap.add_argument("--delay-cap-s", type=float, default=2.0)
    ap.add_argument("--max-detect-loss", type=float, default=0.10)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--reuse", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    dest = Path(a.dest)
    RESULTS_DIR.mkdir(exist_ok=True)
    cfg = json.loads(CONFIG_PATH.read_text())
    t1, t2 = float(cfg["caution"]), float(cfg["halt"])
    man = pd.read_csv(dest / "seq_manifest.csv")
    cache = RESULTS_DIR / "phase7_seq_scores.csv"

    if a.smoke:
        sub = man.iloc[::max(1, len(man) // 12)].head(12)
        sc = score_frames(dest, sub, a.ckpt, a.batch, a.workers)
        print("\n=== SMOKE TEST: scoring ran ===")
        print(f"scored {len(sc)} frames, mean {np.mean(list(sc.values())):.2f}; nothing saved")
        return

    if a.reuse and cache.exists():
        scores = pd.read_csv(cache).drop_duplicates("frame_id").set_index("frame_id").score.to_dict()
        print(f"Reusing {len(scores)} saved scores.")
    else:
        scores = score_frames(dest, man, a.ckpt, a.batch, a.workers)
    man["score"] = man.frame_id.map(scores)
    man = man.dropna(subset=["score"]).sort_values(["window", "t"])
    man.to_csv(cache, index=False)

    windows, kinds = [], []
    for _, g in man.groupby("window", sort=True):
        windows.append(g.reset_index(drop=True))
        kinds.append(g.kind.iloc[0])
    fold, seen = [], {"hazard": 0, "normal": 0}
    for k in kinds:
        fold.append(seen[k] % 2)
        seen[k] += 1
    n_h = sum(k == "hazard" for k in kinds)
    print(f"\n{len(windows)} windows ({n_h} hazard onsets, {len(windows) - n_h} normal), "
          f"{len(man)} frames; thresholds caution {t1:.2f}, halt {t2:.2f}; "
          f"{a.fps / a.step:.1f} frames per second after subsampling (fps {a.fps:g} assumed)")
    cap = a.delay_cap_s * a.fps / a.step

    grid = run_grid(windows, t1, t2)
    out = grid.copy()
    for c in ("median_caution_delay", "median_halt_delay"):
        out[c.replace("delay", "delay_s")] = seconds(out[c], a.step, a.fps).round(2)
    out.to_csv(RESULTS_DIR / "phase7_fsm_grid.csv", index=False)

    def view(df):
        d = df.copy()
        for c in ("median_caution_delay", "median_halt_delay"):
            d[c] = seconds(d[c], a.step, a.fps).round(2)
        d = d.rename(columns={"median_caution_delay": "caution_delay_s", "median_halt_delay": "halt_delay_s"})
        cols = ["caution_frames", "halt_frames", "release_frames", "halt_detect", "caution_detect",
                "halt_delay_s", "caution_delay_s", "false_halt_per_1000", "false_halt_episodes",
                "halt_dropouts_per_onset", "normal_in_halt_%", "normal_in_caution_%"]
        return d[cols].round(3)

    pd.set_option("display.width", 220)
    print("\n=== Held-out check: settings chosen on one half of the windows, reported on the other ===")
    held = []
    for f_test in (0, 1):
        cal = [w for w, fd in zip(windows, fold) if fd != f_test]
        tst = [w for w, fd in zip(windows, fold) if fd == f_test]
        pick = choose(run_grid(cal, t1, t2), cap, a.max_detect_loss)
        kc, kh, m = int(pick.caution_frames), int(pick.halt_frames), int(pick.release_frames)
        for name, params in (("per-frame rule", (1, 1, 1)), ("chosen on other half", (kc, kh, m))):
            r = simulate(tst, t1, t2, *params)
            held.append({"test_half": f_test, "rule": name, "caution_frames": params[0],
                         "halt_frames": params[1], "release_frames": params[2], **r})
    held_df = pd.DataFrame(held)
    held_df.to_csv(RESULTS_DIR / "phase7_fsm_heldout.csv", index=False)
    print(view(held_df).assign(test_half=held_df.test_half, rule=held_df.rule).to_string(index=False))

    best = choose(grid, cap, a.max_detect_loss)
    kc, kh, m = int(best.caution_frames), int(best.halt_frames), int(best.release_frames)
    print("\n=== All windows: per-frame rule vs the five best settings under the selection rule ===")
    base = grid[(grid.caution_frames == 1) & (grid.halt_frames == 1) & (grid.release_frames == 1)]
    ok = grid[(grid.halt_detect >= base.halt_detect.iloc[0] - a.max_detect_loss) &
              (grid.median_halt_delay <= cap)]
    top = ranked(ok).head(5)
    print(view(pd.concat([base, top]).drop_duplicates(["caution_frames", "halt_frames", "release_frames"])).to_string(index=False))
    print(f"\nChosen (all windows): caution_frames={kc}, halt_frames={kh}, release_frames={m}")

    print("\nTimelines around the onset (n = Normal, c = Caution, H = Halt; X = labelled hazard):")
    shown = 0
    for w, k in zip(windows, kinds):
        if k != "hazard" or shown >= 3:
            continue
        j = int(w.onset_t.iloc[0])
        lo, hi = max(0, j - 20), min(len(w), j + 60)
        truth = "".join("X" if l != 0 else "." for l in w.label.values[lo:hi])
        lines = {"per-frame": StreamFSM(t1, t2, 1, 1, 1).run(w.score.values),
                 "chosen": StreamFSM(t1, t2, kc, kh, m).run(w.score.values)}
        print(f"  window {w.window.iloc[0]}, onset marked at column {j - lo}")
        print(f"    truth     {truth}")
        for name, st in lines.items():
            print(f"    {name:9} " + "".join(LETTER[s] for s in st[lo:hi]))
        shown += 1

    if a.write:
        cfg["fsm"] = {"caution_frames": kc, "halt_frames": kh, "release_frames": m,
                      "frame_step": a.step, "fps": a.fps,
                      "note": f"chosen on {n_h} hazard onsets; fps {a.fps:g} assumed"}
        CONFIG_PATH.write_text(json.dumps(cfg, indent=2))
        print(f"\nWrote the chosen setting to {CONFIG_PATH}")
    print("\nSaved: results/phase7_seq_scores.csv, phase7_fsm_grid.csv, phase7_fsm_heldout.csv")


if __name__ == "__main__":
    main()
'''

FILES['tests/test_fsm.py'] = r'''"""Streaming state machine: persistence, hysteresis, and the simulation used to choose settings."""
import numpy as np
import pandas as pd

from app.fsm import CAUTION, HALT, NORMAL, StreamFSM
from phase7_stream_fsm import simulate

T1, T2 = 56.0, 60.0


def instant(s):
    return HALT if s >= T2 else CAUTION if s >= T1 else NORMAL


def test_default_settings_equal_the_per_frame_rule():
    s = np.random.default_rng(0).uniform(30, 80, 500)
    assert StreamFSM(T1, T2).run(s) == [instant(x) for x in s]


def test_single_frame_spike_is_ignored_with_persistence():
    fsm = StreamFSM(T1, T2, caution_frames=2, halt_frames=3, release_frames=3)
    assert set(fsm.run([45] * 5 + [70] + [45] * 5)) == {NORMAL}


def test_halt_needs_consecutive_frames():
    states = StreamFSM(T1, T2, 1, 3, 1).run([70, 70, 45, 70, 70, 70])
    assert states == [CAUTION, CAUTION, NORMAL, CAUTION, CAUTION, HALT]


def test_release_needs_consecutive_clean_frames():
    states = StreamFSM(T1, T2, 1, 1, release_frames=3).run([70, 45, 45, 45, 45])
    assert states == [HALT, HALT, HALT, NORMAL, NORMAL]


def test_halt_falls_back_to_caution_when_score_stays_between_thresholds():
    states = StreamFSM(T1, T2, 1, 1, release_frames=2).run([70, 58, 58])
    assert states == [HALT, HALT, CAUTION]


def test_reset_returns_to_normal():
    fsm = StreamFSM(T1, T2)
    fsm.run([70])
    fsm.reset()
    assert fsm.state == NORMAL and fsm.frames == 0


def windows(seed=0):
    rng = np.random.default_rng(seed)
    out = []

    def base():
        return np.where(rng.random(150) < 0.03, rng.uniform(62, 72, 150), rng.normal(46, 3, 150))

    for _ in range(6):
        out.append(pd.DataFrame({"score": base(), "label": 0, "onset_t": -1}))
    for _ in range(4):
        s = base()
        s[54:] = rng.normal(68, 4, 96)
        label = np.r_[np.zeros(50, int), np.ones(100, int)]
        out.append(pd.DataFrame({"score": s, "label": label, "onset_t": 50}))
    return out


def test_persistence_removes_false_halts_without_losing_detections():
    w = windows()
    plain = simulate(w, T1, T2, 1, 1, 1)
    persistent = simulate(w, T1, T2, 2, 3, 3)
    assert plain["false_halt_episodes"] > 0
    assert persistent["false_halt_per_1000"] < plain["false_halt_per_1000"]
    assert persistent["halt_detect"] == 1.0
    assert persistent["median_halt_delay"] >= plain["median_halt_delay"]


def test_release_hysteresis_reduces_stop_go_flicker():
    w = windows()
    assert simulate(w, T1, T2, 1, 3, 5)["halt_dropouts_per_onset"] <= \
        simulate(w, T1, T2, 1, 3, 1)["halt_dropouts_per_onset"]
'''

for rel, content in FILES.items():
    p = Path(rel)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    print("wrote", rel)
print("Done. Next: python scripts/fetch_sequences.py --dest <raw folder> --plan-only")