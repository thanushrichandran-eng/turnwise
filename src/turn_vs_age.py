import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("outputs/features_v2.csv")
feats = ["age", "turn_duration_s", "turn_heel_strikes", "go_step_time"]

tasks = [
    ("Healthy vs ortho, XSens only", "MTw Awinda XSens", ["healthy", "ortho"]),
    ("Healthy vs neuro, TechnoConcept only", "TechnoConcept", ["healthy", "neuro"]),
]

rng = np.random.default_rng(0)


def orient(x, y):
    return x if roc_auc_score(y, x) >= 0.5 else -x


for title, sensor, grp in tasks:
    sub = df[(df["sensor"] == sensor) & (df["group"].isin(grp))]
    s = sub.groupby("subject").agg(group=("group", "first"), **{f: (f, "mean") for f in feats}).reset_index()
    s = s.dropna()
    y = (s["group"] != "healthy").astype(int).to_numpy()

    print("=" * 78)
    print(title)
    print("Subjects:", s.groupby("group")["subject"].count().to_dict())

    print("\n--- Spearman correlation between features (subject level) ---")
    print(s[feats].corr(method="spearman").round(2).to_string())

    # Paired bootstrap of AUC differences
    X = {f: orient(s[f].to_numpy(), y) for f in feats}
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    pairs = [("turn_duration_s", "go_step_time"), ("turn_duration_s", "age")]
    diffs = {p: [] for p in pairs}
    for _ in range(2000):
        idx = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        for a, b in pairs:
            diffs[(a, b)].append(roc_auc_score(y[idx], X[a][idx]) - roc_auc_score(y[idx], X[b][idx]))
    print("\n--- Paired bootstrap: AUC difference (95% range). If it includes 0, no clear difference ---")
    for (a, b), d in diffs.items():
        lo, hi = np.percentile(d, [2.5, 97.5])
        print(f"{a} minus {b}: mean {np.mean(d):+.3f}  [{lo:+.3f}, {hi:+.3f}]")

    # Cross-validated logistic regression: does turn add on top of age?
    sets = {
        "age": ["age"],
        "turn_duration": ["turn_duration_s"],
        "go_step_time": ["go_step_time"],
        "age + turn_duration": ["age", "turn_duration_s"],
        "age + go_step_time": ["age", "go_step_time"],
        "age + turn_duration + go_step_time": ["age", "turn_duration_s", "go_step_time"],
    }
    print("\n--- Cross-validated AUC (logistic regression, 20 repeats of 5-fold) ---")
    for name, cols in sets.items():
        aucs = []
        for seed in range(20):
            cv = StratifiedKFold(5, shuffle=True, random_state=seed)
            model = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
            p = cross_val_predict(model, s[cols], y, cv=cv, method="predict_proba")[:, 1]
            aucs.append(roc_auc_score(y, p))
        print(f"{name:38s} AUC = {np.mean(aucs):.3f} +/- {np.std(aucs):.3f}")