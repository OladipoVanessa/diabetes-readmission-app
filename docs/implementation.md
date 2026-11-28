# Implementation brief

## Scope and users

Hypothetical care coordination team, operations analyst and model governance reviewer. The release supports historical analysis and a fictional discharge review workflow. No EHR write-back, patient outreach, real clinical use, automated decisions or production access controls are in scope.

## Functional requirements and acceptance criteria

| ID | Requirement | Acceptance criterion | Evidence |
|---|---|---|---|
| FR-01 | Historical KPI dashboard | Eligible encounters, unique patients and readmission rate match the generated report | Manual UI review; report consistency test |
| FR-02 | Fictional encounter ranking | Six invented encounters return finite scores between 0 and 1 | Automated model schema and score test; manual UI review |
| FR-03 | Review workflow | Marking an encounter reviewed changes its status within the session | Manual UI review |
| FR-04 | Capacity simulation | Selecting a validation policy threshold changes alert and missed-case counts | Manual UI review |
| FR-05 | Governance reporting | Display model comparison, test metrics, TreeSHAP and subgroup results | Generated evaluation report; manual UI review |
| FR-06 | API | Valid fictional request returns estimate, threshold and flag; invalid values and extra fields return 422 | Automated API test |
| FR-07 | Interoperability | Simulated resource contains a RiskAssessment type, fictional subject and probability | Automated response-shape test; not formal FHIR conformance |

## Process map

```mermaid
flowchart TD
 A[Fictional discharge encounter] --> B[Input validation]
 B --> C[Model estimate and explanation]
 C --> D{Above illustrative threshold?}
 D -- Yes --> E[Flag for simulated review]
 D -- No --> F[Below threshold]
 E --> G[Human reviews context]
 F --> G
 G --> H[Mark reviewed in demo session]
 H --> I[Optional export of fictional result]
```

## Release checklist

1. Install dependencies; run `python -m pytest -q tests/test_release.py`.
2. Launch `python -m streamlit run app.py`. Inspect every workspace at desktop and narrow widths.
3. In the queue, choose a case and mark it reviewed. Verify the status and export a fictional FHIR response.
4. Change the workload threshold and verify counts change; check model governance table and subgroup selection.
5. Launch API locally and open `/docs`. Try a valid fictional request and an invalid length of stay.
6. Confirm that no raw CSV, notebook, credentials, or patient identifiers are staged before publishing.

Automated tests have been executed; manual browser UAT remains pending until the owner runs the application. The tests are scoped to the release suite, not historical local scratch files.
