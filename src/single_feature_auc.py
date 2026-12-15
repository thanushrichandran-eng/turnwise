import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

df = pd.read_csv("outputs/features_v2.csv")

features = [
    "age", "go_step_time", "go_cadence", "go_asymmetry_pct", "go_step_time_sd",
    "back_step_time", "back_cadence", "back_asymmetry_pct",
    "turn_duration_s", "turn_heel_strikes", "turn_step_time", "turn_angle_abs",
]

tasks = [
    ("Healthy vs ortho, XSens only", "MTw Awinda XSens", ["healthy", "ortho"]),
    ("Healthy vs neuro, TechnoConcept only", "TechnoConcept", ["healthy", "neuro"]),
]

rng = np.random.default_rng(0)


def boot_auc(x_pos, x_neg, n=1000):
    """Bootstrap AUC, resampling subjects inside each class."""
    out = []
    for _ in range(n):
        p = rng.choice(x_pos, len(x_pos), replace=True)
        q = rng.choice(x_neg, len(x_neg), replace=True)
        y = np.r_[np.ones(len(p)), np.zeros(len(q))]
        out.append(roc_auc_score(y, np.r_[p, q]))
    return np.percentile(out, [2.5, 97.5])


for title, sensor, groups_in_task in tasks:
    sub = df[(df["sensor"] == sensor) & (df["group"].isin(groups_in_task))]
    subj = sub.groupby("subject").agg(
        group=("group", "first"),
        **{f: (f, "mean") for f in features},
    ).reset_index()

    print("=" * 78)
    print(title)
    print(subj.groupby("group")["subject"].count().to_dict(), "(subject-level, one row per subject)")
    print(f"{'feature':20s} {'AUC':>6s}  {'95% range':>14s}  direction in patients")

    rows = []
    for f in features:
        d = subj[["group", f]].dropna()
        pos = d.loc[d["group"] != "healthy", f].to_numpy()
        neg = d.loc[d["group"] == "healthy", f].to_numpy()
        if len(pos) < 3 or len(neg) < 3:
            continue
        y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
        auc = roc_auc_score(y, np.r_[pos, neg])
        lo, hi = boot_auc(pos, neg)
        direction = "higher" if auc >= 0.5 else "lower"
        if auc < 0.5:  # flip so that AUC always reads as strength
            auc, lo, hi = 1 - auc, 1 - hi, 1 - lo
        rows.append((f, auc, lo, hi, direction))

    for f, auc, lo, hi, direction in sorted(rows, key=lambda r: -r[1]):
        print(f"{f:20s} {auc:6.3f}  [{lo:5.3f}, {hi:5.3f}]  {direction}")