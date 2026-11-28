# CarePredict
### Responsible AI for Hospital Readmission Management

Imagine a hospital discharges 100 patients today, but its care team only has time to give 25 of them extra attention. How could the team decide which cases to review first?

**CarePredict explores how hospitals can balance early readmission risk, limited staff capacity and imperfect AI predictions.** It is an interactive decision-support prototype, built using historical hospital data and fictional review workflows.

## The problem

When patients return to the hospital soon after discharge, it can put additional pressure on patients, staff, hospital capacity and budgets. Certain excess readmissions can also reduce Medicare payments under the [Hospital Readmissions Reduction Program](https://www.cms.gov/medicare/payment/prospective-payment-systems/acute-inpatient-pps/hospital-readmissions-reduction-program-hrrp).

I wanted to explore how hospitals could use data to prioritize follow-up reviews, understand the workload created by AI alerts, and evaluate whether those alerts are worth acting on.

## The big question: is an AI alert worth a team's time?

On **19,802 previously unseen historical encounters**, an illustrative policy flagged 4,872 cases (24.6%) for review.

| 979 | 3,893 | 1,237 |
| :---: | :---: | :---: |
| Early readmissions correctly flagged | False alerts | Early readmissions missed |

About one in five flagged cases experienced early readmission. This makes the operational trade-off visible: a useful alert must be weighed against the time required to review it and the cases the model misses.

**Try the Hospital planning workspace:** adjust the alert threshold, expected discharges, minutes per review, staff availability and assumed hourly labor cost. See whether the resulting workload fits your hypothetical capacity. These are scenario estimates, not actual hospital staffing requirements, savings or prevented readmissions.

## What can you do with CarePredict?

| Try this | What you will see |
|---|---|
| Explore hospital trends | Understand who was readmitted and how frequently in the historical dataset. |
| Review a fictional patient | Add an invented encounter, see its estimate, explore the factors behind it, and mark the case reviewed. |
| Test a different scenario | Change fictional encounter details and compare the model's output. |
| Plan staff workload | Adjust the alert threshold and staffing assumptions to explore workload, review labor and missed cases. |
| Investigate the AI | Compare models, inspect their errors and examine performance across demographic groups. |
| Explore system integration | Try a REST API locally and export a simulated FHIR healthcare data response. |

## What did the data tell me?

| 99,343 | 69,990 | 11.39% |
| :---: | :---: | :---: |
| Eligible hospital encounters | Unique patients | Observed early readmission rate |

I compared four models and tested whether adding 500 synthetic encounters improved prediction. It did not provide a meaningful advantage, so I selected XGBoost trained on real historical data.

I also calibrated the model's probability estimates, checked performance across demographic groups and documented risks and limitations. The model's discrimination remains modest; it is not a substitute for clinical judgment. See the [model card](docs/model_card.md) for the full results.

**The takeaway:** a prediction is only useful if the people receiving it can act on it. Model performance, missed cases and staff capacity need to be considered together.

## How to try it

The trained model and aggregate results are included. No raw patient dataset is needed to run the demo.

From a checkout of the main branch, with Python 3.11, run:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Start on **Home**, then click **Try the workload simulator** or **Open patient review**. Select one of the example encounters or add your own fictional case. Explore its estimate, mark it reviewed, and try a different scenario.

## Behind the scenes

Historical data → cleaning and feature engineering → patient-level validation → model training → calibration → application, SQL analytics and API.

**Tools:** Python, SQL (SQLite), XGBoost, scikit-learn, Streamlit, FastAPI, Git and simulated FHIR R4.

### How the project evolved

- **November–December 2025:** Individual diabetes readmission prediction project through the Xorbix Innovation Lab, with machine-learning experiments and an initial Streamlit prototype.
- **November 2026:** Modernized the original project into CarePredict, adding patient-disjoint validation, model calibration, responsible AI evaluation, SQL analytics, an interactive review workflow, workload planning and simulated interoperability.

Development took place in two phases rather than continuously throughout the year.

Want to go deeper? See the [model card](docs/model_card.md), [business requirements and implementation guide](docs/implementation.md), [evaluation results](artifacts/evaluation.json) and [technical experiment notes](https://github.com/OladipoVanessa/diabetes-readmission-app/blob/a26310f1d56a1a47ffb3f8461d13cbf63191abbb/README.md).

Run the release tests with `python -m pytest -q tests/test_release.py`. For the local API, run `python -m uvicorn api:app --port 8000` and open `http://127.0.0.1:8000/docs`.

## Data and limitations

Source: [Diabetes 130-US Hospitals for Years 1999–2008 (UCI)](https://archive.ics.uci.edu/dataset/296/diabetes-130-us-hospitals-for-years-1999-2008). To reproduce training, place the source `diabetic_data.csv` in `data/` and run `python train.py`.

CarePredict is an educational research prototype using fictional demo cases. It is not clinically validated, connected to an actual hospital system or intended for clinical decisions. The historical diabetes cohort does not reproduce Medicare's condition-specific readmission measures, and no hospital savings or prevented readmissions are claimed.
