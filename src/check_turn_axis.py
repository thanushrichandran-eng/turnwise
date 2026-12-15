import os
import glob
import json
import numpy as np
import pandas as pd

BASE = "data/raw/dataset/data"
rows = []

for top in ["healthy", "neuro", "ortho"]:
    top_path = os.path.join(BASE, top)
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
                with open(os.path.join(trial_path, trial_name + "_meta.json")) as f:
                    meta = json.load(f)
                fs = meta["freq"]
                u0, u1 = meta["uturnBoundaries"]
                proc = glob.glob(os.path.join(trial_path, "*processed*"))[0]
                g = pd.read_csv(proc, sep="\t", usecols=["LB_Gyr_X", "LB_Gyr_Y", "LB_Gyr_Z"])
                row = {"trial": trial_name, "group": meta["group"], "sensor": meta.get("sensor")}
                for axis in ["X", "Y", "Z"]:
                    seg = g[f"LB_Gyr_{axis}"].to_numpy()[u0:u1 + 1]
                    row[f"angle_{axis}"] = float(np.degrees(np.sum(seg) / fs))
                rows.append(row)

df = pd.DataFrame(rows)
for axis in ["X", "Y", "Z"]:
    df[f"abs_{axis}"] = df[f"angle_{axis}"].abs()
df["dominant_axis"] = df[["abs_X", "abs_Y", "abs_Z"]].idxmax(axis=1).str.replace("abs_", "")
df["dominant_abs_angle"] = df[["abs_X", "abs_Y", "abs_Z"]].max(axis=1)

os.makedirs("outputs", exist_ok=True)
df.to_csv("outputs/turn_axis_check.csv", index=False)

print("Trials:", len(df))
print("\n--- Median absolute turn angle per axis (degrees) ---")
print(df[["abs_X", "abs_Y", "abs_Z"]].median().round(1).to_string())

print("\n--- Which axis rotates most during the U-turn ---")
print(df["dominant_axis"].value_counts().to_string())

print("\n--- Dominant axis by sensor type ---")
print(pd.crosstab(df["sensor"], df["dominant_axis"]).to_string())

print("\n--- Absolute angle of the dominant axis ---")
print(df["dominant_abs_angle"].describe().round(1).to_string())

near = ((df["dominant_abs_angle"] > 120) & (df["dominant_abs_angle"] < 240)).mean() * 100
print(f"\nShare of trials where dominant-axis angle is between 120 and 240 degrees: {near:.1f} %")

print("\n--- Mean dominant-axis angle per group ---")
print(df.groupby("group")["dominant_abs_angle"].mean().round(1).to_string())
print("Saved: outputs/turn_axis_check.csv")