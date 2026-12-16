from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Breast Cancer Prediction", layout="wide")
st.title("Breast Cancer Prediction")
folder = Path(__file__).parent


@st.cache_data
def load_measurements():
    return pd.read_csv(folder / "breast-cancer.csv").drop(columns=["id", "diagnosis"])


data = load_measurements()


def update_fields(sample=None):
    for feature in data.columns:
        if sample is None or st.session_state.get(feature) is None:
            st.session_state[feature] = None if sample is None else float(sample[feature])


def fill_blanks():
    update_fields(data.sample().iloc[0])


fill, clear = st.columns(2)
fill.button("Fill blanks randomly", on_click=fill_blanks)
clear.button("Clear form", on_click=update_fields)

groups = [("_mean", "Mean"), ("_se", "Standard error"), ("_worst", "Worst")]
values = {}
for column, (suffix, name) in zip(st.columns(3), groups):
    with column, st.container(border=True):
        st.subheader(name)
        for feature in data.columns:
            if feature.endswith(suffix):
                label = feature.removesuffix(suffix).replace("_", " ").capitalize()
                values[feature] = st.number_input(
                    label, min_value=0.0, value=None, step=0.0001, format="%g", key=feature
                )

if st.button("Run prediction", type="primary"):
    if None in values.values():
        st.warning("Complete the measurements or use Fill blanks randomly.")
    else:
        model = joblib.load(folder / "model.pkl")
        scaler = joblib.load(folder / "scaler.pkl")
        frame = pd.DataFrame([values], columns=scaler.feature_names_in_)
        prediction = model.predict(scaler.transform(frame))[0]
        label = "Malignant (M)" if prediction == 1 else "Benign (B)"
        st.success(f"Model prediction: {label}")
