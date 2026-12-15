import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline

df = pd.read_csv("outputs/features_v2.csv")
df["sensor_code"] = (df["sensor"] == "TechnoConcept").astype(int)

y = df["group"]
groups = df["subject"]

straight = [
    "go_step_time", "go_step_time_sd", "go_cadence", "go_stride_left", "go_stride_right", "go_asymmetry_pct",
    "back_step_time", "back_step_time_sd", "back_cadence", "back_stride_left", "back_stride_right", "back_asymmetry_pct",
]
turn = ["turn_duration_s", "turn_heel_strikes", "turn_step_time", "turn_angle_abs"]

feature_sets = {
    "age only": ["age"],
    "sensor type only": ["sensor_code"],
    "straight walking": straight,
    "turning": turn,
    "straight + turning": straight + turn,
}

print("Trials:", len(df), "| Subjects:", df['subject'].nunique())
print("Chance level (balanced accuracy, 3 groups): 0.333")
print("Excluded on purpose: turn direction, sensor type (except its own baseline), session, days, step counts\n")

for name, cols in feature_sets.items():
    scores = []
    for seed in [0, 1, 2]:
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        for train_idx, test_idx in cv.split(df, y, groups):
            # no subject may appear in both train and test
            assert set(groups.iloc[train_idx]).isdisjoint(set(groups.iloc[test_idx]))
            model = make_pipeline(
                SimpleImputer(strategy="median"),
                RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                       random_state=seed, n_jobs=-1),
            )
            model.fit(df.iloc[train_idx][cols], y.iloc[train_idx])
            pred = model.predict(df.iloc[test_idx][cols])
            scores.append(balanced_accuracy_score(y.iloc[test_idx], pred))
    print(f"{name:20s} balanced accuracy = {np.mean(scores):.3f} +/- {np.std(scores):.3f}  ({len(scores)} folds)")