import sys
sys.path.append("data/raw/dataset/quick_start")

import numpy as np
from load_data import load_trial

base_path = "data/raw/dataset/data"
trial = load_trial(base_path, "HS_2_1")
meta = trial["metadata"]
df = trial["data_processed"]
fs = meta["freq"]
u0, u1 = meta["uturnBoundaries"]

# Each event pair = [toe-off, heel-strike]
left = np.array(meta["leftGaitEvents"])
right = np.array(meta["rightGaitEvents"])


def phase_of(sample):
    if sample < u0:
        return "go"
    if sample <= u1:
        return "uturn"
    return "back"


def mean_stride(events, phase):
    hs = events[:, 1]
    vals = [(b - a) / fs for a, b in zip(hs[:-1], hs[1:])
            if phase_of(a) == phase and phase_of(b) == phase]
    return np.mean(vals) if vals else None


# --- Left-right asymmetry of stride time (straight phases) ---
for phase in ["go", "back"]:
    L = mean_stride(left, phase)
    R = mean_stride(right, phase)
    if L is None or R is None:
        print(phase, ": not enough strides")
        continue
    asym = abs(L - R) / (0.5 * (L + R)) * 100
    print(f"{phase}: left {L:.3f} s | right {R:.3f} s | asymmetry {asym:.2f} %")

# --- Turn duration ---
print("\nTurn duration (s):", round((u1 - u0) / fs, 2))

# --- Turn angle: integrate lower-back gyroscope X (same method as the authors' plot_data.py) ---
gyr = df["LB_Gyr_X"].to_numpy()
angle_deg = np.degrees(np.cumsum(gyr) / fs)
turn_angle = angle_deg[u1] - angle_deg[u0]
print("Turn angle from lower back gyro X (degrees):", round(turn_angle, 1))

# --- Heel strikes that are annotated inside the turn ---
hs_all = sorted([(int(s), "L") for s in left[:, 1]] + [(int(s), "R") for s in right[:, 1]])
in_turn = [(s, f) for s, f in hs_all if phase_of(s) == "uturn"]
print("Annotated heel strikes inside the turn:", len(in_turn))
steps_turn = [(s2 - s1) / fs for (s1, f1), (s2, f2) in zip(in_turn[:-1], in_turn[1:]) if f1 != f2]
if steps_turn:
    print("Step times inside the turn (s):", [round(x, 2) for x in steps_turn])