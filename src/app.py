import glob
import json
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

BASE = "data/raw/dataset/data"
st.set_page_config(page_title="TURNWISE", layout="wide")


@st.cache_data
def load_features():
    return pd.read_csv("outputs/features_v2.csv")


@st.cache_data
def load_signals(trial):
    folder = glob.glob(f"{BASE}/*/*/*/{trial}")[0]
    with open(os.path.join(folder, f"{trial}_meta.json")) as f:
        meta = json.load(f)
    proc = glob.glob(os.path.join(folder, "*processed*"))[0]
    sig = pd.read_csv(proc, sep="\t", usecols=["LF_Gyr_Y", "RF_Gyr_Y"])
    return meta, sig


def fmt(value, unit="", digits=2):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "n/a"
    return f"{value:.{digits}f}{unit}"


feat = load_features()

st.title("TURNWISE")
st.caption("Clinical gait movement explorer. Research prototype, not a diagnostic tool. "
           "Data: Voisard et al. (2025), Scientific Data, CC BY 4.0.")

# ---------------- Sidebar: choose a trial ----------------
st.sidebar.header("Choose a recording")
group = st.sidebar.selectbox("Group", sorted(feat["group"].unique()))
subjects = sorted(feat.loc[feat["group"] == group, "subject"].unique())
subject = st.sidebar.selectbox("Participant", subjects)
trials = sorted(feat.loc[feat["subject"] == subject, "trial"].unique())
trial = st.sidebar.selectbox("Trial", trials)

row = feat[feat["trial"] == trial].iloc[0]
meta, sig = load_signals(trial)
fs = meta["freq"]
t = np.arange(len(sig)) / fs
u0, u1 = meta["uturnBoundaries"]

# ---------------- Participant info ----------------
st.subheader(f"{subject}  |  {trial}")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Group", f"{row['group']} ({row['pathologyKey']})")
c2.metric("Age", fmt(row["age"], digits=0))
c3.metric("Sex", str(row["gender"]))
c4.metric("Sensor system", "XSens" if "XSens" in str(row["sensor"]) else "TechnoConcept")

# ---------------- Waves ----------------
fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                    subplot_titles=("Left foot: angular velocity", "Right foot: angular velocity"))

for r, (col, events) in enumerate([("LF_Gyr_Y", meta["leftGaitEvents"]),
                                   ("RF_Gyr_Y", meta["rightGaitEvents"])], start=1):
    fig.add_trace(go.Scatter(x=t, y=sig[col], mode="lines", line=dict(width=1.2),
                             name=col, showlegend=False), row=r, col=1)
    for toe_off, heel_strike in events:  # each pair = [toe-off, heel-strike] = one swing phase
        fig.add_vrect(x0=toe_off / fs, x1=heel_strike / fs, fillcolor="red", opacity=0.12,
                      line_width=0, row=r, col=1)
    fig.add_vrect(x0=u0 / fs, x1=u1 / fs, fillcolor="orange", opacity=0.20,
                  line_width=0, row=r, col=1)
    fig.update_yaxes(title_text="rad/s", row=r, col=1)

fig.update_xaxes(title_text="Time (s)", row=2, col=1)
fig.update_layout(height=520, margin=dict(l=10, r=10, t=40, b=10))
st.plotly_chart(fig, width="stretch")
st.caption("Red bands = swing phase (toe-off to heel-strike). Orange band = U-turn, as annotated in the dataset.")

# ---------------- Gait numbers ----------------
st.subheader("Gait parameters for this trial")
st.caption("Computed from the dataset's annotated gait events. Straight walking is analysed separately from the turn.")
a, b, c = st.columns(3)
with a:
    st.markdown("**Straight walking: out**")
    st.metric("Step time", fmt(row["go_step_time"], " s", 3))
    st.metric("Cadence", fmt(row["go_cadence"], " steps/min", 1))
    st.metric("Stride-time asymmetry", fmt(row["go_asymmetry_pct"], " %", 2))
with b:
    st.markdown("**Straight walking: back**")
    st.metric("Step time", fmt(row["back_step_time"], " s", 3))
    st.metric("Cadence", fmt(row["back_cadence"], " steps/min", 1))
    st.metric("Stride-time asymmetry", fmt(row["back_asymmetry_pct"], " %", 2))
with c:
    st.markdown("**U-turn**")
    st.metric("Turn duration (annotated)", fmt(row["turn_duration_s"], " s", 2))
    st.metric("Heel strikes annotated in turn", fmt(row["turn_heel_strikes"], digits=0))
    st.metric("Turn angle (abs, lower back gyro)", fmt(row["turn_angle_abs"], " deg", 0))

# ---------------- Healthy reference ----------------
st.subheader("Compare with healthy reference")

metrics = {
    "Step time, out (s)": "go_step_time",
    "Cadence, out (steps/min)": "go_cadence",
    "Stride-time asymmetry, out (%)": "go_asymmetry_pct",
    "Step time, back (s)": "back_step_time",
    "Cadence, back (steps/min)": "back_cadence",
    "Stride-time asymmetry, back (%)": "back_asymmetry_pct",
    "Turn duration (s)": "turn_duration_s",
    "Heel strikes in turn": "turn_heel_strikes",
    "Turn angle (deg)": "turn_angle_abs",
}

age_window = st.slider("Age window around this participant (± years)", 5, 20, 10)

healthy = (
    feat[feat["group"] == "healthy"]
    .groupby("subject")
    .agg(age=("age", "first"), **{c: (c, "mean") for c in metrics.values()})
    .reset_index()
)

if pd.isna(row["age"]):
    st.info("Age is missing for this participant, so no age-matched reference can be shown.")
else:
    ref = healthy[healthy["age"].between(row["age"] - age_window, row["age"] + age_window)]
    ref = ref[ref["subject"] != subject]
    if len(ref) > 0:
        st.caption(
            f"Reference: healthy participants aged {ref['age'].min():.0f} to {ref['age'].max():.0f} "
            f"(n = {len(ref)}). Range shown = 10th to 90th percentile of their subject-level averages. "
            "About 1 in 5 healthy people fall outside this range by definition, so being outside it is not a diagnosis. "
            "Both recording systems are pooled."
        )
    if len(ref) < 10:
        st.warning("Fewer than 10 healthy participants in this age window. Treat the range as very rough, or widen the window.")

    table = []
    for label, col in metrics.items():
        value = row[col]
        vals = ref[col].dropna()
        if len(vals) >= 5 and not pd.isna(value):
            lo, med, hi = np.percentile(vals, [10, 50, 90])
            if col.endswith("asymmetry_pct"):
                position = "above range" if value > hi else "not above range"
            else:
                position = "below range" if value < lo else ("above range" if value > hi else "within range")
            table.append({
                "Measure": label,
                "This trial": round(float(value), 2),
                "Healthy median": round(float(med), 2),
                "Healthy 10th to 90th": f"{lo:.2f} to {hi:.2f}",
                "Compared with reference": position,
            })

    if table:
        st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")
    else:
        st.info("Not enough healthy reference data in this age window.")