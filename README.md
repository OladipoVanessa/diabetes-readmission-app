# CarePredict | Hospital Readmission Intelligence

**A healthcare operations and responsible-AI portfolio project**  
Python · XGBoost · scikit-learn · Streamlit · SQLite · FastAPI · FHIR R4 (simulation)

CarePredict explores how historical hospital encounter data can support a hypothetical discharge-review workflow. It combines predictive modeling, operational analytics, explainability and an interoperability sandbox. Originally developed as an individual diabetes readmission prediction project in 2025, it was modernized in 2026 to improve reproducibility, data quality, validation and usability.

> Research prototype only. The model is not clinically validated. Use fictional cases only. No actual EHR connection, clinical deployment, prevention claim or CMS penalty calculation is provided.

## Business problem

Unplanned readmissions create operational and financial pressures for hospitals. The CMS Hospital Readmissions Reduction Program (HRRP) can reduce applicable Medicare inpatient payments by up to 3% for excess readmissions for specified conditions and procedures. Diabetes is not a standalone HRRP measure. This project's historical diabetes cohort and recorded `<30` outcome do not reproduce CMS measure definitions, risk adjustment or preventability. The application instead demonstrates how teams might explore alert workload, model limitations and a simulated review queue.

## Application

| Workspace | Capability |
|---|---|
| Overview | Historical cohort KPIs, SQL-based age-group analysis and adjustable workload scenarios |
| Care coordination | Six invented encounters, ranked model estimates, session-only review status, individual TreeSHAP explanations and hypothetical input scenarios |
| Model governance | Four-model comparison, held-out metrics, calibration, confusion matrix, global TreeSHAP and subgroup audit |
| Interoperability | Simulated request payload, downloadable FHIR R4 RiskAssessment-shaped JSON and local FastAPI service |

## Run the demo

Python 3.11 recommended. The trained model, preprocessing configuration and aggregate report are included; **the raw dataset is not required to run the demo**.

```bash
python -m pip install -r requirements.txt
python -m pytest -q tests/test_release.py
python -m streamlit run app.py
```

For local API documentation:

```bash
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/docs. Use the fictional examples in `demo.py`. Requests with extra fields or out-of-range values are rejected. The API is a local educational service; authentication, access controls and production monitoring are not implemented.

## Data and method

The input corresponds to the [Diabetes 130-US Hospitals for Years 1999–2008](https://archive.ics.uci.edu/dataset/296/diabetes-130-us-hospitals-for-years-1999-2008) dataset (Strack et al., 2014, UCI Machine Learning Repository, DOI: 10.24432/C5230J). The raw CSV is intentionally not redistributed. The code retains the source's `<30` category as supplied; it does not reconstruct exact dates or determine preventability.

- 101,766 original encounters; 99,343 eligible after excluding selected death/hospice dispositions (11, 13, 14, 19, 20, 21). This is a project cohort rule, not a universal clinical definition.
- 69,990 unique patients; 11,314 early readmissions (11.39%). Preserve lab `None` as a distinct category; represent unknowns explicitly; drop weight due to high missingness.
- Four engineered features: age midpoint, total prior visits, previous inpatient indicator and procedures per day.
- Patient-disjoint train/validation/test partitions: 59,814 / 19,727 / 19,802 encounters. Fit transformations only on training data. No race or gender in predictors; retained for subgroup evaluation. Proxy bias remains possible.
- Compare logistic regression, balanced logistic regression, real-only weighted XGBoost and XGBoost with 500 assumption-driven synthetic training rows. Identical real validation set; synthetic rows never enter validation or test. Augmentation did not demonstrate a material benefit, so real-only XGBoost is the release model.
- Fit sigmoid calibration on one patient-disjoint validation subset, choose a threshold on another to flag approximately 25% of encounters, and evaluate on the reserved real test cohort. The 25% assumption is an illustrative capacity scenario, not a clinical or hospital-approved policy.

```mermaid
flowchart LR
    A[Historical CSV] --> B[Clean and engineer features]
    B --> C[Patient-disjoint split]
    C --> D[Model comparison]
    D --> E[Calibrate and set policy]
    E --> F[Independent holdout evaluation]
    F --> G[Model JSON and aggregate report]
    G --> H[Streamlit demo]
    G --> I[FastAPI sandbox]
    B --> J[SQLite aggregation]
    J --> G
```

### Results

| Validation model | Accuracy | Precision | Recall | F1 | ROC-AUC | Average precision |
|---|---:|---:|---:|---:|---:|---:|
| Logistic regression | .8862 | .5574 | .0151 | .0294 | .6611 | .2105 |
| Balanced logistic regression | .6656 | .1826 | .5551 | .2748 | .6620 | .2098 |
| XGBoost | .6447 | .1785 | .5861 | .2736 | .6676 | .2194 |
| XGBoost + synthetic | .6426 | .1769 | .5835 | .2715 | .6672 | .2197 |

Validation predictions above use the original default cutoff. Final results use a separately calibrated estimate and a workload-based cutoff.

| Held-out test (19,802 encounters) | Result |
|---|---:|
| ROC-AUC | 0.6610 |
| Average precision | 0.2213 |
| Calibrated threshold | 0.1366 |
| Alert rate | 24.60% |
| Precision | 20.09% |
| Recall | 44.18% |
| Brier score, before / after calibration | 0.2221 / 0.0949 |
| Correctly flagged / false alerts / missed | 979 / 3,893 / 1,237 |

The model has modest discrimination. Calibration improves Brier score on this historical holdout but does not establish reliability in a current hospital population. The large false-alert burden and missed cases are central limitations, not hidden performance costs. No subgroup analysis establishes that the model is fair. More detailed numbers are in `artifacts/evaluation.json`.

## Reproduce the experiment

Download the source dataset from UCI, extract `diabetic_data.csv` to `data/` (ignored by Git), then run:

```bash
python train.py
# Alternatively: python train.py /path/to/diabetic_data.csv
```

This regenerates the model, explicit preprocessing parameters and aggregate evaluation report. Reference training environment: pandas 2.2.3, scikit-learn 1.8.0, XGBoost 3.1.3, NumPy 2.3.5. Library versions can produce minor numerical differences.

## Project structure

```text
app.py                 Streamlit workspace
api.py                 FastAPI prediction and simulated FHIR endpoints
preprocess.py          Ingestion and cohort rules
features.py            Shared feature engineering
synthetic.py           Training-only synthetic experiment
train.py               Model training, calibration, evaluation and export
predict.py             Portable inference and TreeSHAP
analytics.py           SQLite analytical query
interoperability.py     FHIR-shaped output
demo.py                Fictional cases and API schema
artifacts/             Model, configuration and aggregate evaluation
tests/test_release.py  Automated release checks
docs/                  Implementation and governance notes
```

## Governance and implementation

See [implementation and acceptance criteria](docs/implementation.md) and [model card](docs/model_card.md). The review workflow is simulated; no real patient records, PHI, medical advice, automated outreach, clinical recommendations or hospital savings are provided. External validation, prospective workflow evaluation, regulatory review, security hardening, and FHIR implementation-guide validation would be required before any clinical use.

## References

- [UCI dataset and citation](https://archive.ics.uci.edu/dataset/296/diabetes-130-us-hospitals-for-years-1999-2008)
- [CMS Hospital Readmissions Reduction Program](https://www.cms.gov/medicare/payment/prospective-payment-systems/acute-inpatient-pps/hospital-readmission-reduction-program-hrrp)
- [HL7 FHIR R4 RiskAssessment](https://hl7.org/fhir/R4/riskassessment.html)
