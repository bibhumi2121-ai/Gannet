import json
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from pathlib import Path

st.set_page_config(page_title="RAP-Strength Predictor", page_icon="🏗️", layout="wide")

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "artifacts" / "rf_geo_model.joblib"
META_PATH = ROOT / "artifacts" / "model_metadata.json"

FEATURES = ["Cement", "NCA", "NFA", "CRAP", "FRAP", "ZSF", "SS", "Water", "SP"]
UNITS = {
    "Cement": "kg/m³", "NCA": "kg/m³", "NFA": "kg/m³",
    "CRAP": "kg/m³", "FRAP": "kg/m³", "ZSF": "kg/m³",
    "SS": "kg/m³", "Water": "kg/m³", "SP": "kg/m³"
}

st.title("RAP-Strength Predictor")
st.caption("Machine-learning-based compressive strength prediction for RAP-based concrete")
st.info("Research decision-support prototype. Predictions are model estimates, not a substitute for laboratory testing or applicable design standards.")

if not MODEL_PATH.exists():
    st.error("The trained model is not available yet.")
    st.markdown("**First-time setup:** place `rap_compressive_strength.xlsx` in the `data` folder, then run `python train_model.py` from this project directory. After training completes, restart this app.")
    st.stop()

model = joblib.load(MODEL_PATH)
metadata = json.loads(META_PATH.read_text(encoding="utf-8")) if META_PATH.exists() else {}

tab1, tab2, tab3 = st.tabs(["Single prediction", "Batch prediction", "Model information"])

with tab1:
    st.subheader("Enter concrete mix proportions")
    st.write("Enter the nine input variables using the same units and definitions as the research dataset.")
    with st.form("single_prediction"):
        cols = st.columns(3)
        values = {}
        defaults = metadata.get("input_medians", {})
        for i, feature in enumerate(FEATURES):
            with cols[i % 3]:
                values[feature] = st.number_input(
                    f"{feature} ({UNITS[feature]})",
                    min_value=0.0,
                    value=float(defaults.get(feature, 0.0)),
                    step=1.0,
                    format="%.4f",
                    key=f"single_{feature}"
                )
        submitted = st.form_submit_button("Predict compressive strength", type="primary")
    if submitted:
        row = pd.DataFrame([[values[f] for f in FEATURES]], columns=FEATURES)
        prediction = float(model.predict(row)[0])
        st.success(f"Predicted compressive strength: **{prediction:.2f} MPa**")
        st.caption("This is a point prediction. Do not interpret it as a confidence interval or guaranteed test result.")

with tab2:
    st.subheader("Upload multiple concrete mix designs")
    st.write("Upload a CSV or Excel file containing all nine input columns. The `Actual` target column is not required.")
    uploaded = st.file_uploader("Choose CSV or Excel file", type=["csv", "xlsx"], key="batch_file")
    if uploaded is not None:
        try:
            if uploaded.name.lower().endswith(".csv"):
                batch = pd.read_csv(uploaded)
            else:
                batch = pd.read_excel(uploaded)
            missing = [c for c in FEATURES if c not in batch.columns]
            if missing:
                st.error("Missing required input columns: " + ", ".join(missing))
            else:
                X_batch = batch[FEATURES].copy()
                if X_batch.isna().all(axis=1).any():
                    st.error("At least one row has all nine input values missing. Correct the file and upload it again.")
                elif (X_batch.select_dtypes(include=[np.number]) < 0).any().any():
                    st.error("Negative mix-proportion values were detected. Check the input file.")
                else:
                    predictions = model.predict(X_batch)
                    result = batch.copy()
                    result["Predicted Compressive Strength (MPa)"] = predictions
                    st.dataframe(result, use_container_width=True)
                    st.download_button(
                        "Download predictions (CSV)",
                        result.to_csv(index=False).encode("utf-8"),
                        file_name="rap_strength_predictions.csv",
                        mime="text/csv"
                    )
        except Exception as exc:
            st.error(f"Could not read or process the uploaded file: {exc}")

with tab3:
    st.subheader("Model and training information")
    st.markdown("**Selected model:** Random Forest optimized using Golden Eagle Optimization (RF-GEO)")
    st.markdown("**Target:** Actual compressive strength (MPa)")
    st.markdown("**Inputs:** " + ", ".join(FEATURES))
    if metadata:
        a, b, c = st.columns(3)
        a.metric("Training dataset rows", metadata.get("dataset_rows", "—"))
        b.metric("Input variables", len(FEATURES))
        c.metric("Test R²", f'{metadata.get("test_metrics", {}).get("R2", float("nan")):.3f}')
        st.write("Optimized Random Forest parameters")
        st.json(metadata.get("best_parameters", {}))
        st.write("Held-out test metrics")
        st.json(metadata.get("test_metrics", {}))
        st.caption(metadata.get("data_note", ""))
    st.warning("The reported metrics are specific to the supplied dataset and the documented train/test split. External validation on independent laboratory data is recommended before field or engineering use.")
