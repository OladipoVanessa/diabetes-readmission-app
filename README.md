# Diabetes Readmission Risk | Healthcare AI Prototype

An interactive Streamlit proof of concept for exploring 30-day hospital readmission risk among patients with diabetes at discharge. The project demonstrates how a trained machine-learning model can be integrated into a user-facing healthcare analytics workflow.

**Status:** Hackathon prototype for educational and portfolio use. Not clinically validated, not a medical device, and not intended for patient-care decisions.

## Problem and approach

Unplanned readmissions can disrupt continuity of care and increase healthcare resource use. This prototype illustrates how information available at discharge could be transformed into structured model inputs and used to generate a model score for further investigation.

```mermaid
flowchart LR
    A[Illustrative discharge form] --> B[Feature mapping]
    B --> C[25-feature input]
    C --> D[Saved XGBoost model]
    D --> E[Exploratory model score]
```

## What is implemented

- Interactive discharge assessment form with demographic, utilization and treatment inputs.
- Feature mapping to the 25 named columns expected by the saved model.
- XGBoost inference using a serialized JSON model.
- Streamlit presentation of an exploratory model score.

## Model details

The following configuration was recovered from the committed model artifact, not from a new training run.

| Setting | Value |
| --- | --- |
| Algorithm | XGBoost gradient-boosted trees |
| Objective | Binary logistic classification |
| Trees | 200 |
| Maximum depth | 3 |
| Learning rate | 0.1 |
| Positive class weight | Approximately 7.83 |
| Configured evaluation metric | AUC-PR |
| Input features | 25 |

The configured metric is **not** a measured performance result. Training data provenance, preprocessing, label definition, validation split, achieved performance and calibration are not documented in this repository. The existing artifact is preserved unchanged.

## Run locally

From the repository root, in a Python environment:

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# On Windows PowerShell instead: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Use fictional examples only. Do not enter real patient data. Dependency compatibility and end-to-end inference still require verification.

## Repository layout

```text
.
├── app.py                 # Streamlit demonstration
├── model/
│   └── safe_model.json    # Original saved XGBoost model
├── requirements.txt       # Application dependencies
└── README.md              # Project documentation
```

## Responsible AI and limitations

- The current interface uses illustrative encodings and fixed defaults for fields not collected in the form. These must be reconciled with the original training preprocessing before interpreting model scores.
- The model includes demographic variables. Subgroup performance, fairness and potential proxy effects have not been assessed here.
- Class weighting can affect probability calibration; scores must not be interpreted as calibrated individual risk.
- No clinical risk thresholds or care recommendations have been validated.
- No EHR or FHIR integration is implemented. A future integration would require validated field mappings, appropriate authorization and privacy controls, and clinical governance.
- The original training notebook and reproducible evaluation results are needed to establish data provenance and assess predictive performance.

## Next steps

Recover the original training workflow, reproduce evaluation with an appropriate holdout set, verify the feature contract and defaults, and then add model explanation, calibration and subgroup evaluation where supported by the data. Capture screenshots of the verified application for the portfolio.

