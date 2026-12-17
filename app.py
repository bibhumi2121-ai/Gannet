#Experimental Testing and Metaheuristic Optimization with Explainable AI for Predicting the Compressive Strength of RAP-stabilized Concrete

import json
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------
st.set_page_config(
    page_title="Experimental Testing and Metaheuristic Optimization with Explainable AI for Predicting the Compressive Strength of RAP-stabilized Concrete
",
    page_icon="🏗️",
    layout="centered",
    initial_sidebar_state="collapsed"
)

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "artifacts" / "rf_geo_model.joblib"
META_PATH = ROOT / "artifacts" / "model_metadata.json"

FEATURES = [
    "Cement", "NCA", "NFA", "CRAP", "FRAP",
    "ZSF", "SS", "Water", "SP"
]

UNITS = {
    feature: "kg/m³" for feature in FEATURES
}

# --------------------------------------------------
# CUSTOM CSS - PORTRAIT STYLE
# --------------------------------------------------
st.markdown("""
<style>
    .block-container {
        max-width: 780px;
        padding-top: 2rem;
        padding-bottom: 1rem;
    }

    .main-title {
        text-align: center;
        font-size: 30px;
        font-weight: 750;
        color: #24527A;
        margin-bottom: 4px;
    }

    .sub-title {
        text-align: center;
        font-size: 14px;
        color: #777777;
        margin-bottom: 25px;
    }

    .footer {
        text-align: center;
        color: #777777;
        font-size: 13px;
        border-top: 1px solid #dddddd;
        padding-top: 15px;
        margin-top: 40px;
    }

    div.stButton > button,
    div.stFormSubmitButton > button {
        width: 100%;
        border-radius: 8px;
        font-weight: 600;
    }

    div[data-testid="stMetric"] {
        background-color: #f0f5fa;
        padding: 15px;
        border-radius: 10px;
    }

    @media (max-width: 600px) {
        .block-container {
            padding-left: 1rem;
            padding-right: 1rem;
        }
        .main-title {
            font-size: 25px;
        }
    }
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# APPLICATION HEADER
# --------------------------------------------------
st.markdown(
    '<div class="main-title">RAP-Strength Predictor</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">'
    'Experimental Testing and Metaheuristic Optimization with Explainable AI for Predicting the Compressive Strength of RAP-stabilized Concrete'
    '</div>',
    unsafe_allow_html=True
)

# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------
if not MODEL_PATH.exists():
    st.error("The trained model is not available.")
    st.info(
        "Please ensure rf_geo_model.joblib is uploaded "
        "inside the artifacts folder of the GitHub repository."
    )
    st.stop()

try:
    model = joblib.load(MODEL_PATH)

    metadata = (
        json.loads(META_PATH.read_text(encoding="utf-8"))
        if META_PATH.exists()
        else {}
    )

except Exception as e:
    st.error("Unable to load the trained model.")
    st.exception(e)
    st.stop()

# --------------------------------------------------
# TWO APPLICATION TABS
# --------------------------------------------------
tab1, tab2 = st.tabs([
    "Single Prediction",
    "Batch Prediction"
])

# ==================================================
# TAB 1: SINGLE PREDICTION
# ==================================================
with tab1:

    st.subheader("Concrete Mix Proportions")

    st.write(
        "Enter the nine input parameters to estimate "
        "the compressive strength of RAP-based concrete."
    )

    with st.form("single_prediction"):

        values = {}
        defaults = metadata.get("input_medians", {})

        # Portrait arrangement: two columns of inputs
        for i in range(0, len(FEATURES), 2):

            cols = st.columns(2)

            for j, col in enumerate(cols):

                index = i + j

                if index < len(FEATURES):

                    feature = FEATURES[index]

                    with col:
                        values[feature] = st.number_input(
                            f"{feature} ({UNITS[feature]})",
                            min_value=0.0,
                            value=float(defaults.get(feature, 0.0)),
                            step=1.0,
                            format="%.4f",
                            key=f"single_{feature}"
                        )

        submitted = st.form_submit_button(
            "Predict Compressive Strength",
            type="primary"
        )

    if submitted:

        row = pd.DataFrame(
            [[values[f] for f in FEATURES]],
            columns=FEATURES
        )

        try:
            prediction = float(model.predict(row)[0])

            st.success("Prediction completed successfully.")

            st.metric(
                label="Predicted Compressive Strength",
                value=f"{prediction:.2f} MPa"
            )

            st.caption(
                "The predicted value is a model estimate "
                "and should be validated through laboratory testing."
            )

        except Exception as e:
            st.error(f"Prediction failed: {e}")


# ==================================================
# TAB 2: BATCH PREDICTION
# ==================================================
with tab2:

    st.subheader("Batch Prediction")

    st.write(
        "Upload a CSV or Excel file containing the nine "
        "concrete mix input parameters."
    )

    st.info(
        "Required columns: Cement, NCA, NFA, CRAP, FRAP, "
        "ZSF, SS, Water and SP."
    )

    uploaded = st.file_uploader(
        "Upload concrete mix dataset",
        type=["csv", "xlsx"],
        key="batch_file"
    )

    if uploaded is not None:

        try:

            if uploaded.name.lower().endswith(".csv"):
                batch = pd.read_csv(uploaded)
            else:
                batch = pd.read_excel(uploaded)

            missing = [
                c for c in FEATURES
                if c not in batch.columns
            ]

            if missing:

                st.error(
                    "Missing required columns: "
                    + ", ".join(missing)
                )

            else:

                X_batch = batch[FEATURES].copy()

                # Validate numeric input
                for c in FEATURES:
                    X_batch[c] = pd.to_numeric(
                        X_batch[c], errors="coerce"
                    )

                if X_batch.isna().all(axis=1).any():

                    st.error(
                        "Some rows contain no valid input values."
                    )

                elif (X_batch < 0).any().any():

                    st.error(
                        "Negative mix proportions detected. "
                        "Please correct the uploaded dataset."
                    )

                else:

                    predictions = model.predict(X_batch)

                    result = batch.copy()

                    result[
                        "Predicted Compressive Strength (MPa)"
                    ] = predictions

                    st.success(
                        f"Predictions generated for "
                        f"{len(result)} concrete mix designs."
                    )

                    st.dataframe(
                        result,
                        use_container_width=True,
                        hide_index=True
                    )

                    st.download_button(
                        "Download Prediction Results",
                        result.to_csv(index=False).encode("utf-8"),
                        file_name="RAP_Strength_Predictions.csv",
                        mime="text/csv",
                        type="primary"
                    )

        except Exception as e:

            st.error(
                f"Unable to process the uploaded file: {e}"
            )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------
st.markdown("""
<div class="footer">
    <div>Developed by</div>
    <strong>Dr. Bibhu Prasad Mishra</strong>
    <br>
    </div>
""", unsafe_allow_html=True)
