import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("outputs/features_v2.csv")

straight = ["go_step_time", "go_step_time_sd", "go_asymmetry_pct",
            "back_step_time", "back_step_time_sd", "back_asymmetry_pct"]
turn = ["turn_duration_s", "turn_angle_abs", "turn_step_time"]

tasks = [
    ("Healthy vs ortho, XSens only", "MTw Awinda XSens", ["healthy", "ortho"]),
    ("Healthy vs neuro, TechnoConcept only", "TechnoConcept", ["healthy", "neuro"]),
]

sets = {
    "age": ["age"],
    "straight": straight,
    "turn": turn,
    "straight + turn": straight + turn,
    "straight + age": straight + ["age"],
    "straight + turn + age": straight + turn + ["age"],
}

pairs = [
    ("straight + turn", "straight"),
    ("straight + turn + age", "straight + age"),
]

rng = np.random.default_rng(0)


def oof_predictions(s, y, cols, repeats=20):
    """Out-of-fold predictions, averaged over repeated 5-fold splits (one row per subject)."""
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
    print(title)
    print("Subjects:", s.groupby("group")["subject"].count().to_dict())

    preds = {name: oof_predictions(s, y, cols) for name, cols in sets.items()}

    print("\n--- Cross-validated AUC (one row per subject) ---")
    for name, p in preds.items():
        print(f"{name:26s} AUC = {roc_auc_score(y, p):.3f}")

    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    print("\n--- Does turning add information? AUC difference with bootstrap 95% range ---")
    for a, b in pairs:
        d = []
        for _ in range(2000):
            idx = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
            d.append(roc_auc_score(y[idx], preds[a][idx]) - roc_auc_score(y[idx], preds[b][idx]))
        lo, hi = np.percentile(d, [2.5, 97.5])
        print(f"{a} minus {b}: {roc_auc_score(y, preds[a]) - roc_auc_score(y, preds[b]):+.3f}  [{lo:+.3f}, {hi:+.3f}]")