# TURNWISE

An exploratory gait analysis project built on a public clinical dataset of wearable-sensor recordings. It asks one question: **does the 180-degree turn carry information that straight walking does not?**

This is a research prototype and a learning project. It is not a diagnostic tool and makes no clinical claims.

## Data

Voisard C. et al. (2025). *A Dataset of Clinical Gait Signals with Wearable Sensors from Healthy, Neurological, and Orthopedic Cohorts.* Scientific Data. DOI: 10.1038/s41597-025-05959-w. Data: https://doi.org/10.6084/m9.figshare.28806086 (CC BY 4.0).

260 participants, 1,356 trials, four IMUs (head, lower back, both feet) at 100 Hz, walking about 8 to 10 m, a 180-degree turn, and walking back. The data is not included in this repository. Download it and place it in `data/raw/dataset/`.

## What is in this repository

- `src/extract_features.py`: step time, cadence, stride-time asymmetry (straight walking, out and back) and turn features for every trial, from the dataset's annotated gait events and U-turn boundaries.
- `src/check_turn_axis.py`, `src/fix_turn_features.py`: checks which gyroscope axis carries the turn (lower back X in all 1,356 trials) and builds the final feature table.
- `src/check_confounds.py`, `src/check_sensor_confound.py`: checks of age, sensor system and turn direction as confounders.
- `src/baseline_models.py`, `src/same_sensor_models.py`, `src/single_feature_auc.py`, `src/turn_vs_age.py`, `src/turn_adds_info.py`, `src/turn_independent.py`: experiments, always split by participant.
- `src/app.py`: Streamlit dashboard with real signals, gait parameters and an age-matched healthy reference range.

## Findings so far (preliminary)

- Turning on lower-back gyroscope X is consistent across both sensor systems, about 170 degrees on average.
- Sensor system alone predicts the group better than any gait feature (balanced accuracy 0.63 vs 0.52 for three groups). Ortho recordings are all XSens and most neuro recordings are TechnoConcept, so group comparisons were repeated within one sensor system.
- Healthy vs neuro (TechnoConcept only, 20 healthy and 133 neuro participants): turn duration had the strongest single-feature AUC (0.87, 95% bootstrap range 0.78 to 0.94). Adding turn features to straight-walking features improved AUC by 0.11 (range 0.05 to 0.18). With an independently estimated turn duration the gain was smaller, 0.06 (range 0.01 to 0.12).
- Healthy vs ortho (XSens only, 54 healthy and 44 ortho participants): no evidence that turning adds information. Age explains most of the separation (healthy mean 31, ortho mean 61).

## Limitations

- Only 20 healthy participants in the healthy vs neuro comparison, so ranges are wide.
- Features were screened on the same data used to report results. These findings need confirmation on other data.
- The neuro group mixes several conditions with different turning patterns.
- Turn boundaries and gait events come from the dataset's annotations. The exact detection method was not verified, and the independent estimate agreed only moderately (Spearman 0.72).
- Turn direction differs systematically between groups for reasons not established here, so it was excluded from all models.
- Stride-time asymmetry is a crude measure and showed little signal.
- Heel-strike and toe-off meaning was taken from the dataset authors' plotting code.

## Run it

Python 3.12. Install: numpy, pandas, scipy, matplotlib, scikit-learn, streamlit, plotly. Then, from the project root:

    python src/extract_features.py
    python src/check_turn_axis.py
    python src/fix_turn_features.py
    python -m streamlit run src/app.py
