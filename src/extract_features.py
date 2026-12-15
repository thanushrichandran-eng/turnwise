import os
import json
import glob
import numpy as np
import pandas as pd

BASE = "data/raw/dataset/data"
OUT = "outputs/features.csv"


def phase_of(sample, u0, u1):
    if sample < u0:
        return "go"
    if sample <= u1:
        return "uturn"
    return "back"


def stride_list(events, phase, u0, u1, fs):
    hs = events[:, 1]
    return [(b - a) / fs for a, b in zip(hs[:-1], hs[1:])
            if phase_of(a, u0, u1) == phase and phase_of(b, u0, u1) == phase]


def extract(trial_path, trial_name):
    meta_file = os.path.join(trial_path, trial_name + "_meta.json")
    with open(meta_file) as f:
        meta = json.load(f)

    fs = meta["freq"]
    ub = meta.get("uturnBoundaries")
    left = np.array(meta.get("leftGaitEvents") or [])
    right = np.array(meta.get("rightGaitEvents") or [])
    if ub is None or left.ndim != 2 or right.ndim != 2:
        raise ValueError("missing uturn boundaries or gait events")
    u0, u1 = ub

    row = {
        "trial": trial_name,
        "subject": meta.get("subject"),
        "group": meta.get("group"),
        "pathologyKey": meta.get("pathologyKey"),
        "age": meta.get("age"),
        "gender": meta.get("gender"),
        "session": meta.get("session"),
        "daysSinceFirstSession": meta.get("daysSinceFirstSession"),
        "protocol": meta.get("protocol"),
    }

    # Heel strikes of both feet, in time order
    hs_all = sorted([(int(s), "L") for s in left[:, 1]] + [(int(s), "R") for s in right[:, 1]])

    for phase in ["go", "back"]:
        steps = [(s2 - s1) / fs for (s1, f1), (s2, f2) in zip(hs_all[:-1], hs_all[1:])
                 if f1 != f2 and phase_of(s1, u0, u1) == phase and phase_of(s2, u0, u1) == phase]
        L = stride_list(left, phase, u0, u1, fs)
        R = stride_list(right, phase, u0, u1, fs)
        row[f"{phase}_n_steps"] = len(steps)
        row[f"{phase}_step_time"] = np.mean(steps) if steps else np.nan
        row[f"{phase}_step_time_sd"] = np.std(steps) if steps else np.nan
        row[f"{phase}_cadence"] = 60 / np.mean(steps) if steps else np.nan
        row[f"{phase}_stride_left"] = np.mean(L) if L else np.nan
        row[f"{phase}_stride_right"] = np.mean(R) if R else np.nan
        if L and R:
            row[f"{phase}_asymmetry_pct"] = abs(np.mean(L) - np.mean(R)) / (0.5 * (np.mean(L) + np.mean(R))) * 100
        else:
            row[f"{phase}_asymmetry_pct"] = np.nan

    # Turn features
    row["turn_duration_s"] = (u1 - u0) / fs
    in_turn = [(s, f) for s, f in hs_all if phase_of(s, u0, u1) == "uturn"]
    row["turn_heel_strikes"] = len(in_turn)
    steps_turn = [(s2 - s1) / fs for (s1, f1), (s2, f2) in zip(in_turn[:-1], in_turn[1:]) if f1 != f2]
    row["turn_step_time"] = np.mean(steps_turn) if steps_turn else np.nan

    proc = glob.glob(os.path.join(trial_path, "*processed*"))
    if proc:
        gyr = pd.read_csv(proc[0], sep="\t", usecols=["LB_Gyr_X"])["LB_Gyr_X"].to_numpy()
        angle = np.degrees(np.cumsum(gyr) / fs)
        row["turn_angle_deg"] = angle[min(u1, len(angle) - 1)] - angle[u0]
    else:
        row["turn_angle_deg"] = np.nan

    return row


rows, failed = [], []
for top in ["healthy", "neuro", "ortho"]:
    top_path = os.path.join(BASE, top)
    if not os.path.isdir(top_path):
        continue
    for cohort in sorted(os.listdir(top_path)):
        cohort_path = os.path.join(top_path, cohort)
        if not os.path.isdir(cohort_path):
            continue
        for subject in sorted(os.listdir(cohort_path)):
            subject_path = os.path.join(cohort_path, subject)
            if not os.path.isdir(subject_path):
                continue
            for trial_name in sorted(os.listdir(subject_path)):
                trial_path = os.path.join(subject_path, trial_name)
                if not os.path.isdir(trial_path):
                    continue
                try:
                    rows.append(extract(trial_path, trial_name))
                except Exception as e:
                    failed.append((trial_name, str(e)))

os.makedirs("outputs", exist_ok=True)
df = pd.DataFrame(rows)
df.to_csv(OUT, index=False)

print("Trials processed:", len(df))
print("Trials failed:", len(failed))
for name, err in failed[:10]:
    print("  failed:", name, "->", err)
print("Trials per group:")
print(df["group"].value_counts().to_string())
print("Unique subjects:", df["subject"].nunique())
print("Subjects with more than one session:", int((df.groupby("subject")["session"].nunique() > 1).sum()))
print("Saved:", OUT)