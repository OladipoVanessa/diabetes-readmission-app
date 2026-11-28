from pathlib import Path

import pandas as pd
import streamlit as st
import xgboost as xgb

st.set_page_config(page_title="CarePredict | Readmission Explorer", layout="wide")


@st.cache_resource
def load_model():
    model = xgb.Booster()
    model.load_model(Path(__file__).resolve().parent / "model" / "safe_model.json")
    return model


def encode_inputs():
    # Legacy encodings; verify against training preprocessing before use.
    race_map = {"Caucasian":1, "African American":2, "Asian":3, "Hispanic":4, "Other":5}
    gender_map = {"Male":1, "Female":0}
    discharge_map = {"Home":1, "Rehab":2, "Home Health":3, "SNF / Nursing Facility":4, "Other":5}
    med_change_map = {"Yes":1, "No":0}

    return pd.DataFrame([{
        "age": age,
        "race": race_map[race],
        "gender": gender_map[gender],
        "time_in_hospital": time_in_hospital,
        "num_lab_procedures": num_lab_procedures,
        "num_procedures": num_procedures,
        "num_medications": num_medications,
        "number_outpatient": 0,
        "number_inpatient": number_inpatient,
        "number_emergency": 0,
        "admission_type_id": 1,
        "discharge_disposition_id": discharge_map[discharge_type],
        "admission_source_id": 1,
        "diag_1": 1,
        "diag_2": 1,
        "diag_3": 1,
        "A1Cresult": 0,
        "diabetesMed": 1,
        "insulin": 1,
        "change": med_change_map[med_change],
        "had_prior_visit": 1 if number_inpatient > 0 else 0,
        "total_visits": number_inpatient,
        "procedure_per_day": num_procedures / max(time_in_hospital, 1),
        "age_group_numeric": age,
        "gender_race_combo": (gender_map[gender] * 10) + race_map[race]
    }])


st.caption("CAREPREDICT  /  HEALTHCARE ANALYTICS")
st.title("Diabetes readmission explorer")
st.markdown("Explore how discharge information feeds a 30-day readmission prediction model.")
st.caption("Research prototype · Fictional cases only · Not for clinical decisions")

with st.container(border=True):
    a, b, c = st.columns(3)
    a.metric("Prediction window", "30 days")
    b.metric("Model inputs", "25 features")
    c.metric("Model", "XGBoost")

assessment, results = st.columns([2, 1], gap="large")

with assessment:
    st.subheader("Discharge assessment")
    st.caption("Enter an illustrative patient profile.")

    with st.form("clinical_form"):
        st.markdown("**Patient profile**")
        left, right = st.columns(2)
        with left:
            age = st.slider("Age (years)", 18, 90, 60)
            race = st.selectbox("Race", ["Caucasian", "African American", "Asian", "Hispanic", "Other"])
        with right:
            gender = st.selectbox("Gender", ["Male", "Female"])
            number_inpatient = st.slider("Prior inpatient visits (12 months)", 0, 10, 0)

        st.divider()
        st.markdown("**Hospital stay and treatment**")
        left, right = st.columns(2)
        with left:
            time_in_hospital = st.slider("Length of stay (days)", 1, 30, 4)
            num_lab_procedures = st.slider("Lab procedures", 0, 100, 40)
            num_procedures = st.slider("Other procedures", 0, 15, 1)
        with right:
            num_medications = st.slider("Medications", 0, 40, 10)
            med_change = st.selectbox("Medication changed?", ["Yes", "No"])
            discharge_type = st.selectbox("Discharge destination", [
                "Home", "Rehab", "Home Health", "SNF / Nursing Facility", "Other"
            ])

        submitted = st.form_submit_button("Run assessment", type="primary", use_container_width=True)

with results:
    st.subheader("Model output")
    with st.container(border=True):
        if submitted:
            model = load_model()
            features = encode_inputs()
            if list(features.columns) != model.feature_names:
                st.error("Input schema does not match the saved model.")
            else:
                score = model.predict(xgb.DMatrix(features))[0]
                st.metric("Exploratory model score", f"{score:.3f}")
                st.caption("Raw output, not a calibrated risk probability.")
                with st.expander("Inspect model inputs"):
                    st.dataframe(features.T.rename(columns={0: "Encoded value"}))
        else:
            st.info("Complete the assessment to explore the model output.")

    with st.container(border=True):
        st.markdown("**About this prototype**")
        st.write("The saved model processes demographic, treatment and hospital utilization features.")
        st.caption("Some features currently use fixed defaults. Encoding, calibration and clinical validity have not been verified.")

    with st.container(border=True):
        st.markdown("**Project history**")
        st.write("Original hackathon prototype: 2025")
        st.caption("Portfolio modernization: 2026")

st.divider()
st.caption("CarePredict · Educational demonstration · Do not enter real patient information.")
