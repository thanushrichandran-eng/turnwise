import numpy as np
import pandas as pd

feat = pd.read_csv("outputs/features.csv")
axis = pd.read_csv("outputs/turn_axis_check.csv")[["trial", "sensor", "angle_X"]]

df = feat.merge(axis, on="trial", how="left")
df["turn_angle_abs"] = df["angle_X"].abs()
df["turn_direction"] = np.where(df["angle_X"] > 0, "positive", "negative")
df["turn_angle_ok"] = df["turn_angle_abs"].between(120, 240)
df = df.drop(columns=["turn_angle_deg", "angle_X"])
df.to_csv("outputs/features_v2.csv", index=False)

print("Shape:", df.shape)

print("\n--- Turn direction per group (positive / negative sign) ---")
print(pd.crosstab(df["group"], df["turn_direction"]).to_string())

print("\n--- Turn angle outside 120-240 degrees (flagged, not deleted) ---")
print("Flagged trials:", int((~df["turn_angle_ok"]).sum()))
print(df.groupby("group")["turn_angle_ok"].apply(lambda s: int((~s).sum())).to_string())

print("\n--- Absolute turn angle per group (degrees) ---")
print(df.groupby("group")["turn_angle_abs"].mean().round(1).to_string())

print("\n--- Age per group (trial level) ---")
print(df.groupby("group")["age"].describe().round(1).to_string())

print("\n--- Does age alone explain the differences? Correlation inside each group ---")
for g, sub in df.groupby("group"):
    print(
        g,
        "| corr(age, go_step_time) =", round(sub["age"].corr(sub["go_step_time"]), 2),
        "| corr(age, turn_duration_s) =", round(sub["age"].corr(sub["turn_duration_s"]), 2),
    )
print("Saved: outputs/features_v2.csv")