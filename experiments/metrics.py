"""Event metrics for streaming decisions; delays are in sampled frames."""
import numpy as np
from app.fsm import StreamFSM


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


