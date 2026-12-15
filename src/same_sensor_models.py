import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline

df = pd.read_csv("outputs/features_v2.csv")

straight = [
    "go_step_time", "go_step_time_sd", "go_cadence", "go_stride_left", "go_stride_right", "go_asymmetry_pct",
    "back_step_time", "back_step_time_sd", "back_cadence", "back_stride_left", "back_stride_right", "back_asymmetry_pct",
]
turn = ["turn_duration_s", "turn_heel_strikes", "turn_step_time", "turn_angle_abs"]

feature_sets = {
    "age only": ["age"],
    "straight walking": straight,
    "turning": turn,
    "straight + turning": straight + turn,
}

tasks = [
    ("Healthy vs ortho, XSens only", "MTw Awinda XSens", ["healthy", "ortho"]),
    ("Healthy vs neuro, TechnoConcept only", "TechnoConcept", ["healthy", "neuro"]),
]

for title, sensor, groups_in_task in tasks:
    sub = df[(df["sensor"] == sensor) & (df["group"].isin(groups_in_task))].reset_index(drop=True)
    y = (sub["group"] != "healthy").astype(int)
    print("=" * 70)
    print(title)
    print("Trials:", len(sub), "| Subjects:", sub["subject"].nunique())
    print(sub.groupby("group")["subject"].nunique().to_string())
    print("Mean age:", sub.groupby("group")["age"].mean().round(1).to_dict())
    print("Chance level (balanced accuracy): 0.500")

    for name, cols in feature_sets.items():
        bal, auc = [], []
        for seed in [0, 1, 2]:
            cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
            for tr, te in cv.split(sub, y, sub["subject"]):
                assert set(sub["subject"].iloc[tr]).isdisjoint(set(sub["subject"].iloc[te]))
                model = make_pipeline(
                    SimpleImputer(strategy="median"),
                    RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                           random_state=seed, n_jobs=-1),
                )
                model.fit(sub.iloc[tr][cols], y.iloc[tr])
                pred = model.predict(sub.iloc[te][cols])
                bal.append(balanced_accuracy_score(y.iloc[te], pred))
                if y.iloc[te].nunique() == 2:
                    proba = model.predict_proba(sub.iloc[te][cols])[:, 1]
                    auc.append(roc_auc_score(y.iloc[te], proba))
        print(f"{name:20s} balanced acc = {np.mean(bal):.3f} +/- {np.std(bal):.3f} | AUC = {np.mean(auc):.3f} +/- {np.std(auc):.3f}")