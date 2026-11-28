# Model card | CarePredict 2026 portfolio release

## Intended use

Demonstrate historical readmission risk modeling and operational alert trade-offs using invented cases. Not intended for clinical or operational deployment, diagnosis, treatment, discharge decisions, individual patient advice or CMS penalty prediction.

## Model and data

Weighted XGBoost, trained on real historical records only. Uses discharge-time clinical and utilization features plus four deterministic engineered variables. Race and gender excluded from model inputs and retained for subgroup auditing. Age brackets are represented by midpoints. Missing laboratory category `None` is retained; no recorded individual test value is inferred.

Patient-disjoint partitions reduce repeated-patient leakage but do not establish temporal, hospital-level or external independence. Records span 1999–2008; hospital/site identifiers and contemporary workflows are not available for external validation here. The outcome is the source's recorded `<30` category, not an adjudicated avoidable readmission or CMS measure. No real encounter rows are served by the application.

## Evaluation and policy

The selected model had slightly stronger validation ROC-AUC than its comparators. Synthetic augmentation did not materially improve ranking. Sigmoid calibration was fit on one validation subset; an illustrative top-quarter workload rule was chosen using a separate validation subset. The final cutoff (0.1366) flags about 24.6% of the test cohort. Test precision 20.1%, recall 44.2%, ROC-AUC 0.661, average precision 0.221. The alert threshold is not a clinical policy.

Subgroup results are descriptive, exclude groups with fewer than 100 encounters or only one observed outcome, and do not adjust for case mix or uncertainty. Exclusion of race and gender does not establish fairness. TreeSHAP is computed using the native XGBoost contributions before calibration; feature effects are associative, not causal. Global contributions summarize the first 2,000 held-out encounters and are not necessarily representative of every subgroup.

## Risks and controls

| Risk | Control in demo | Before real use |
|---|---|---|
| False alarms and missed cases | Explicit threshold simulator and confusion matrix | Clinical workflow evaluation and harm analysis |
| Historical distribution shift | Date and scope disclosure | Contemporary external and prospective validation |
| Bias and proxy features | Descriptive subgroup metrics | Confidence intervals, intersectional and clinical equity review |
| Privacy | Fictional demo inputs, ignored raw data | Security, privacy and regulatory review |
| Integration errors | Input validation and simulated JSON | FHIR conformance, authentication, audit logging and EHR acceptance testing |
| Misinterpretation | No clinical recommendations, no preventability/savings claim | Human oversight, training and approved clinical policy |
