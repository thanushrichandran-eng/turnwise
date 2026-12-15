import sys
sys.path.append("data/raw/dataset/quick_start")

import numpy as np
from load_data import load_trial

base_path = "data/raw/dataset/data"
trial = load_trial(base_path, "HS_2_1")
meta = trial["metadata"]
fs = meta["freq"]
u0, u1 = meta["uturnBoundaries"]

# Each event pair = [toe-off, heel-strike] (confirmed from the authors' plot_data.py)
left = np.array(meta["leftGaitEvents"])
right = np.array(meta["rightGaitEvents"])


def phase_of(sample):
    if sample < u0:
        return "go"
    if sample <= u1:
        return "uturn"
    return "back"


# Heel strikes of both feet, sorted in time
heel_strikes = [(int(s), "L") for s in left[:, 1]] + [(int(s), "R") for s in right[:, 1]]
heel_strikes.sort()

# Step time: heel strike of one foot to heel strike of the other foot (same phase only)
step_times = {"go": [], "back": []}
for (s1, f1), (s2, f2) in zip(heel_strikes[:-1], heel_strikes[1:]):
    p1, p2 = phase_of(s1), phase_of(s2)
    if f1 != f2 and p1 == p2 and p1 in step_times:
        step_times[p1].append((s2 - s1) / fs)


# Stride time: heel strike to the next heel strike of the same foot (same phase only)
def stride_times(events):
    out = {"go": [], "back": []}
    hs = events[:, 1]
    for a, b in zip(hs[:-1], hs[1:]):
        p = phase_of(a)
        if p == phase_of(b) and p in out:
            out[p].append((b - a) / fs)
    return out


left_strides = stride_times(left)
right_strides = stride_times(right)

for phase in ["go", "back"]:
    st = np.array(step_times[phase])
    print(f"--- {phase} ---")
    if len(st) == 0:
        print("no steps found")
        continue
    print("steps counted:", len(st))
    print("mean step time (s):", round(st.mean(), 3), "+/-", round(st.std(), 3))
    print("cadence (steps/min):", round(60 / st.mean(), 1))
    for name, strides in [("Left", left_strides), ("Right", right_strides)]:
        sd = np.array(strides[phase])
        if len(sd) > 0:
            print(name, "mean stride time (s):", round(sd.mean(), 3))