import pandas as pd

df = pd.read_csv("outputs/features.csv")
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)

print("Shape (rows, columns):", df.shape)

print("\n--- Missing values per column (only columns with missing) ---")
missing = df.isna().sum()
print(missing[missing > 0].to_string() if (missing > 0).any() else "None")

print("\n--- Trials per subject ---")
print(df.groupby("subject").size().describe().round(2).to_string())

print("\n--- Group means (straight walking: go phase) ---")
cols = ["go_step_time", "go_cadence", "go_asymmetry_pct"]
print(df.groupby("group")[cols].mean().round(3).to_string())

print("\n--- Group means (turning) ---")
cols = ["turn_duration_s", "turn_step_time", "turn_angle_deg", "turn_heel_strikes"]
print(df.groupby("group")[cols].mean().round(3).to_string())

print("\n--- Turn angle across all trials (should be near 180 if sensible) ---")
print(df["turn_angle_deg"].describe().round(1).to_string())

print("\n--- Subjects with more than one session ---")
multi = df.groupby("subject")["session"].nunique()
multi = multi[multi > 1]
print("Count:", len(multi))
days = df[df["subject"].isin(multi.index)].groupby("subject")["daysSinceFirstSession"].max()
print("Days between first and last session:")
print(days.describe().round(1).to_string())