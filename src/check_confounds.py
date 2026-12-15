import pandas as pd

df = pd.read_csv("outputs/features_v2.csv")
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)

print("--- Turn direction by group and sensor type ---")
print(pd.crosstab([df["group"], df["sensor"]], df["turn_direction"]).to_string())

print("\n--- Turn direction by cohort (pathologyKey) ---")
print(pd.crosstab(df["pathologyKey"], df["turn_direction"]).to_string())

# Subject level: one row per subject (mean of that subject's trials)
cols = ["go_step_time", "go_cadence", "go_asymmetry_pct", "turn_duration_s", "turn_step_time"]
subj = df.groupby("subject").agg(
    group=("group", "first"),
    age=("age", "first"),
    n_trials=("trial", "count"),
    **{c: (c, "mean") for c in cols},
).reset_index()
subj["age_band"] = pd.cut(subj["age"], [0, 39, 59, 74, 120], labels=["<40", "40-59", "60-74", "75+"])

print("\n--- Subjects per age band and group ---")
print(pd.crosstab(subj["age_band"], subj["group"]).to_string())

print("\n--- Mean features per age band and group (subject level) ---")
out = subj.groupby(["age_band", "group"], observed=True)[
    ["go_step_time", "go_cadence", "turn_duration_s"]
].mean().round(3)
print(out.to_string())
print("Saved: nothing, this is a check only")