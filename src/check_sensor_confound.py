import os
import glob
import json
import pandas as pd

BASE = "data/raw/dataset/data"
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)

df = pd.read_csv("outputs/features_v2.csv")

# laterality and clinical deficit side live in the meta files
rows = []
for path in glob.glob(f"{BASE}/*/*/*/*/*_meta.json"):
    with open(path) as f:
        m = json.load(f)
    rows.append({
        "trial": os.path.basename(path).replace("_meta.json", ""),
        "laterality": m.get("laterality"),
        "clinicalDeficitSide": m.get("clinicalDeficitSide"),
    })
meta = pd.DataFrame(rows)
df = df.merge(meta, on="trial", how="left")

print("Max sensor types used by one subject:", df.groupby("subject")["sensor"].nunique().max())

# One row per subject
sub = df.groupby("subject").agg(
    group=("group", "first"),
    cohort=("pathologyKey", "first"),
    sensor=("sensor", "first"),
    age=("age", "first"),
    turn=("turn_duration_s", "mean"),
    step=("go_step_time", "mean"),
).reset_index()

print("\n--- Ages 40-74 only: subjects, turn duration, step time by group and sensor ---")
mid = sub[sub["age"].between(40, 74)]
print(mid.groupby(["group", "sensor"]).agg(
    subjects=("subject", "count"),
    turn_duration=("turn", "mean"),
    step_time=("step", "mean"),
).round(3).to_string())

print("\n--- Same, by cohort and sensor (ages 40-74) ---")
print(mid.groupby(["cohort", "sensor"]).agg(
    subjects=("subject", "count"),
    turn_duration=("turn", "mean"),
    step_time=("step", "mean"),
).round(3).to_string())

print("\n--- Turn direction vs laterality ---")
print(pd.crosstab(df["laterality"].fillna("missing"), df["turn_direction"]).to_string())

print("\n--- Turn direction vs clinical deficit side (non-healthy only) ---")
nh = df[df["group"] != "healthy"]
print(pd.crosstab(nh["clinicalDeficitSide"].fillna("none"), nh["turn_direction"]).to_string())