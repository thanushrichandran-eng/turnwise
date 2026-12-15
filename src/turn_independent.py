import os
import glob
import json
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE = "data/raw/dataset/data"

# ---- 1. Turn duration estimated from the lower-back gyroscope only ----
rows = []
for path in glob.glob(f"{BASE}/*/*/*/*/*_meta.json"):
    trial = os.path.basename(path).replace("_meta.json", "")
    folder = os.path.dirname(path)
    with open(path) as f:
        fs = json.load(f)["freq"]
    proc = glob.glob(os.path.join(folder, "*processed*"))[0]
    g = pd.read_csv(proc, sep="\t", usecols=["LB_Gyr_X"])["LB_Gyr_X"].to_numpy()

    sm = np.abs(uniform_filter1d(g, size=int(fs)))  # 1 s moving average, then absolute value
    peak = int(np.argmax(sm))
    thr = 0.25 * sm[peak]
    left, right = peak, peak
    while left > 0 and sm[left - 1] >= thr:
        left -= 1
    while right < len(sm) - 1 and sm[right + 1] >= thr:
        right += 1
    rows.append({"trial": trial, "turn_indep_s": (right - left) / fs})

ind = pd.DataFrame(rows)
ind.to_csv("outputs/turn_independent.csv", index=False)

df = pd.read_csv("outputs/features_v2.csv").merge(ind, on="trial", how="left")

print("--- Annotated vs independent turn duration ---")
print("Trial-level Spearman correlation:", round(df["turn_duration_s"].corr(df["turn_indep_s"], method="spearman"), 2))
print(df.groupby("group")[["turn_duration_s", "turn_indep_s"]].mean().round(2).to_string())

# ---- 2. Same test as before, with the independent estimate ----
straight = ["go_step_time", "go_step_time_sd", "go_asymmetry_pct",
            "back_step_time", "back_step_time_sd", "back_asymmetry_pct"]

sets = {
    "age": ["age"],
    "straight": straight,
    "turn (annotated)": ["turn_duration_s"],
    "turn (independent)": ["turn_indep_s"],
    "straight + turn (annotated)": straight + ["turn_duration_s"],
    "straight + turn (independent)": straight + ["turn_indep_s"],
    "straight + age": straight + ["age"],
    "straight + turn (independent) + age": straight + ["turn_indep_s", "age"],
}

pairs = [
    ("straight + turn (independent)", "straight"),
    ("straight + turn (independent) + age", "straight + age"),
]

tasks = [
    ("Healthy vs ortho, XSens only", "MTw Awinda XSens", ["healthy", "ortho"]),
    ("Healthy vs neuro, TechnoConcept only", "TechnoConcept", ["healthy", "neuro"]),
]

rng = np.random.default_rng(0)


def oof_predictions(s, y, cols, repeats=20):
    total = np.zeros(len(s))
    for seed in range(repeats):
        cv = StratifiedKFold(5, shuffle=True, random_state=seed)
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=1000),
        )
        total += cross_val_predict(model, s[cols], y, cv=cv, method="predict_proba")[:, 1]
    return total / repeats


for title, sensor, grp in tasks:
    sub = df[(df["sensor"] == sensor) & (df["group"].isin(grp))]
    agg = {c: (c, "mean") for c in set(sum(sets.values(), []))}
    s = sub.groupby("subject").agg(group=("group", "first"), **agg).reset_index()
    s = s.dropna(subset=["age"]).reset_index(drop=True)
    y = (s["group"] != "healthy").astype(int).to_numpy()

    print("=" * 78)
    print(title, "| Subjects:", s.groupby("group")["subject"].count().to_dict())
    preds = {name: oof_predictions(s, y, cols) for name, cols in sets.items()}
    for name, p in preds.items():
        print(f"{name:38s} AUC = {roc_auc_score(y, p):.3f}")

    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    print("\nDoes the independent turn estimate add information? (AUC difference, 95% range)")
    for a, b in pairs:
        d = []
        for _ in range(2000):
            idx = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
            d.append(roc_auc_score(y[idx], preds[a][idx]) - roc_auc_score(y[idx], preds[b][idx]))
        lo, hi = np.percentile(d, [2.5, 97.5])
        print(f"{a} minus {b}: {roc_auc_score(y, preds[a]) - roc_auc_score(y, preds[b]):+.3f}  [{lo:+.3f}, {hi:+.3f}]")