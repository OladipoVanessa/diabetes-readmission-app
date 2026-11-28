from pathlib import Path
import json

import pandas as pd
import streamlit as st

from demo import BASE, CASES, DemoEncounter
from predict import predict, explain, load_release
from interoperability import risk_assessment

st.set_page_config(page_title="CarePredict | Hospital discharge review", page_icon="🏥", layout="wide")
ROOT = Path(__file__).resolve().parent


@st.cache_data
def evaluation():
    return json.loads((ROOT / "artifacts/evaluation.json").read_text())


r = evaluation()
c = r["cohort"]
t = r["test"]
config, _ = load_release()

if "cases" not in st.session_state:
    st.session_state.cases = {key: dict(value) for key, value in CASES.items()}
if "reviewed" not in st.session_state:
    st.session_state.reviewed = []
if "workspace" not in st.session_state:
    st.session_state.workspace = "Home"

pages = ["Home", "Patient review", "Hospital planning", "How the AI works", "System integration"]


def navigate(destination):
    st.session_state.workspace = destination


def age_label(value):
    return value.strip("[)").replace("-", "–") + " years"


def number_field(label, key, high, low=0):
    return st.number_input(label, min_value=low, max_value=high, value=int(BASE[key]), key="new_" + key)


def choice_field(label, key, options, display=None):
    return st.selectbox(label, options, index=options.index(BASE[key]), format_func=display or str, key="new_" + key)


st.sidebar.title("CarePredict")
st.sidebar.caption("Responsible AI for hospital readmission management")
page = st.sidebar.radio("Workspace", pages, key="workspace")
st.sidebar.divider()
st.sidebar.caption("Research prototype • fictional cases only • not for clinical decisions.")

cases = st.session_state.cases
reviewed = st.session_state.reviewed
st.caption("CAREPREDICT / " + page.upper())

if page == "Home":
    st.title("Who might need extra attention after discharge?")
    st.markdown("Imagine a hospital discharges 100 patients today, but its team has capacity to review only 25. CarePredict explores how data and AI might help prioritize those reviews.")
    st.info("The challenge is not just predicting readmissions. It is deciding how many AI alerts a team can reasonably review while accounting for missed cases. This is a fictional, educational workflow—not clinical advice.")
    a, b, d = st.columns(3)
    with a:
        st.subheader("01 · Review a patient")
        st.write("Open the review queue or create a fictional encounter and see how the model responds.")
        st.button("Open patient review", on_click=navigate, args=("Patient review",), type="primary", use_container_width=True)
    with b:
        st.subheader("02 · Plan workload")
        st.write("Explore how changing the alert threshold affects staff workload and missed cases.")
        st.button("Explore hospital planning", on_click=navigate, args=("Hospital planning",), use_container_width=True)
    with d:
        st.subheader("03 · Understand the AI")
        st.write("See what the model gets right, where it fails, and how it was evaluated.")
        st.button("Explore model results", on_click=navigate, args=("How the AI works",), use_container_width=True)
    st.divider()
    st.subheader("What happened when we tested the AI?")
    for col, label, value in zip(st.columns(3), ["Encounters flagged", "Early readmissions identified", "Early readmissions missed"], [f"{t['alerts']:,}", f"{t['tp']:,}", f"{t['fn']:,}"]):
        col.metric(label, value)
    st.write(f"On {t['n']:,} held-out historical encounters, the illustrative policy flagged {t['alert_rate']:.1%} of cases, including {t['fp']:,} false alerts. That is why workload and model reliability matter together.")
    st.button("Try the workload simulator", on_click=navigate, args=("Hospital planning",), type="primary")
    st.divider()
    st.subheader("The historical data behind the demo")
    for col, label, value in zip(st.columns(3), ["Hospital encounters", "Unique patients", "Early readmission rate"], [f"{c['eligible']:,}", f"{c['patients']:,}", f"{c['rate']:.2%}"]):
        col.metric(label, value)
    st.caption("U.S. hospital encounters involving diabetes, 1999–2008. Historical research data, not current hospital statistics.")
    st.markdown("**Why it matters:** Returning to hospital shortly after discharge can place pressure on patients, hospital beds, staffing and budgets. Certain excess readmissions can also affect Medicare payments. This prototype does not calculate penalties or determine preventability.")
    st.caption("Built as an independent 2025–2026 portfolio project.")

elif page == "Patient review":
    st.title("Patient review")
    st.write("Add an invented encounter, inspect the model's estimated chance of early readmission, and track review progress in this session.")
    st.warning("Fictional information only. Do not enter real patient details or use these estimates to make care decisions.")
    with st.expander("＋ Add a fictional encounter"):
        st.caption("Example values are pre-filled. Change any fields to explore a different scenario.")
        with st.form("add_encounter"):
            a, b = st.columns(2)
            with a:
                age = choice_field("Age group", "age", [f"[{i}-{i+10})" for i in range(0, 100, 10)], age_label)
                stay = number_field("Days in hospital", "time_in_hospital", 14, 1)
                inpatient = number_field("Previous inpatient visits", "number_inpatient", 21)
                emergency = number_field("Previous emergency visits", "number_emergency", 76)
                outpatient = number_field("Previous outpatient visits", "number_outpatient", 42)
                medications = number_field("Number of medications", "num_medications", 81, 1)
                diagnoses = number_field("Number of diagnoses", "number_diagnoses", 16, 1)
                procedures = number_field("Number of procedures", "num_procedures", 6)
                labs = number_field("Number of lab procedures", "num_lab_procedures", 132)
            with b:
                admission = choice_field("Admission type", "admission_type_id", [1, 2, 3], {1:"Emergency", 2:"Urgent", 3:"Elective"}.get)
                destination = choice_field("Discharge destination", "discharge_disposition_id", [1, 3, 6], {1:"Home", 3:"Skilled nursing facility", 6:"Home health service"}.get)
                source = choice_field("Admission source", "admission_source_id", [1, 2, 4, 7], {1:"Physician referral", 2:"Clinic referral", 4:"Transfer from hospital", 7:"Emergency room"}.get)
                a1c = choice_field("A1C test result", "A1Cresult", ["None", "Norm", ">7", ">8"], {"None":"Not performed", "Norm":"Normal", ">7":">7%", ">8":">8%"}.get)
                glucose = choice_field("Glucose test result", "max_glu_serum", ["None", "Norm", ">200", ">300"], {"None":"Not performed", "Norm":"Normal", ">200":">200 mg/dL", ">300":">300 mg/dL"}.get)
                insulin = choice_field("Insulin use / change", "insulin", ["No", "Up", "Down", "Steady"])
                change = choice_field("Diabetes medication changed?", "change", ["Ch", "No"], {"Ch":"Yes", "No":"No"}.get)
                diabetes = choice_field("Diabetes medication prescribed?", "diabetesMed", ["Yes", "No"])
            submitted = st.form_submit_button("Add to review queue", type="primary")
        if submitted:
            new = DemoEncounter(age=age, time_in_hospital=stay, num_lab_procedures=labs, num_procedures=procedures, num_medications=medications, number_diagnoses=diagnoses, number_inpatient=inpatient, number_outpatient=outpatient, number_emergency=emergency, admission_type_id=admission, discharge_disposition_id=destination, admission_source_id=source, A1Cresult=a1c, max_glu_serum=glucose, insulin=insulin, change=change, diabetesMed=diabetes)
            new_id = f"DEMO-{len(cases)+1:03d}"
            cases[new_id] = new.model_dump()
            st.session_state.active_case = new_id
            st.success(f"{new_id} added to the queue.")

    scores = predict(list(cases.values()))
    rows = pd.DataFrame({"Case": list(cases), "Age group": [age_label(p["age"]) for p in cases.values()], "Estimate": scores})
    rows["Review flag"] = rows.Estimate.map(lambda p: "Flagged" if p >= config["threshold"] else "Below cutoff")
    rows["Status"] = rows.Case.map(lambda key: "Reviewed" if key in reviewed else "Pending")
    rows = rows.sort_values("Estimate", ascending=False)
    flagged = int((rows["Review flag"] == "Flagged").sum())
    for col, label, value in zip(st.columns(3), ["Fictional encounters", "Flagged for review", "Reviewed"], [len(cases), flagged, len(reviewed)]):
        col.metric(label, value)
    st.subheader("Review queue")
    display = rows.copy()
    display["Estimate"] = display.Estimate.map(lambda p: f"{p:.1%}")
    st.dataframe(display, hide_index=True, use_container_width=True)
    st.caption("Ordered by model estimate, not medical urgency. Review status is session-only.")

    st.subheader("Inspect an encounter")
    case = st.selectbox("Select a fictional case", rows.Case.tolist(), key="active_case")
    row = cases[case]
    p = float(predict([row])[0])
    a, b = st.columns([1, 2])
    with a:
        st.metric("Estimated early readmission chance", f"{p:.1%}")
        st.write("Flagged under the demo policy" if p >= config["threshold"] else "Below the demo alert cutoff")
        st.caption("An estimate from historical data, not a clinical assessment.")
        if case in reviewed:
            st.success("Reviewed")
            if st.button("Return to pending", key="undo_" + case):
                reviewed.remove(case)
                st.rerun()
        elif st.button("Mark reviewed", key="review_" + case, type="primary"):
            reviewed.append(case)
            st.rerun()
        st.download_button("Export simulated result", json.dumps(risk_assessment(case, p), indent=2), file_name=f"{case}.json", mime="application/json")
    with b:
        st.subheader("Encounter summary")
        st.write(f"Age: {age_label(row['age'])} · Hospital stay: {row['time_in_hospital']} days")
        st.write(f"Prior inpatient visits: {row['number_inpatient']} · Emergency visits: {row['number_emergency']} · Medications: {row['num_medications']}")
        with st.expander("What influenced the estimate?", expanded=True):
            st.bar_chart(explain(row).head(8).set_index("feature")["contribution"], horizontal=True)
            st.caption("Positive bars push the raw model score up; negative bars push it down. These associations do not show causes.")
        with st.expander("See all encounter fields"):
            st.json(row)
    with st.expander("Try changing this fictional case"):
        with st.form("scenario_" + case):
            x = dict(row)
            x["time_in_hospital"] = st.number_input("Length of stay (days)", 1, 14, row["time_in_hospital"])
            x["number_inpatient"] = st.number_input("Previous inpatient visits", 0, 21, row["number_inpatient"])
            x["number_emergency"] = st.number_input("Previous emergency visits", 0, 76, row["number_emergency"])
            options = ["None", "Norm", ">7", ">8"]
            x["A1Cresult"] = st.selectbox("A1C result", options, index=options.index(row["A1Cresult"]))
            submit = st.form_submit_button("Compare estimate")
        if submit:
            checked = DemoEncounter(**x)
            estimate = float(predict([checked.model_dump()])[0])
            st.metric("New scenario estimate", f"{estimate:.1%}", delta=f"{(estimate-p)*100:+.1f} percentage points", delta_color="off")
            st.caption("The original case is unchanged. This is a hypothetical input comparison, not a treatment recommendation.")

elif page == "Hospital planning":
    st.title("How many cases can the team review?")
    st.write("Changing the alert cutoff changes how many encounters the model flags. Explore the trade-off using historical validation data.")
    policy = pd.DataFrame(r["policy"])
    cutoffs = policy.threshold.tolist()
    default = min(cutoffs, key=lambda value: abs(value - config["threshold"]))
    cutoff = st.select_slider("Alert cutoff (estimated chance)", options=cutoffs, value=default, format_func=lambda x: f"{x:.1%}")
    row = policy.loc[policy.threshold == cutoff].iloc[0]
    for col, label, val in zip(st.columns(4), ["Flagged for review", "Correctly flagged", "False alerts", "Missed readmissions"], [row.alerts, row.tp, row.fp, row.fn]):
        col.metric(label, f"{int(val):,}")
    st.progress(float(row.alert_rate))
    st.write(f"Review workload: {row.alert_rate:.1%} of {int(row.n):,} historical validation encounters.")
    st.caption("Lower cutoffs generally catch more readmissions, but generate more alerts. A flag is not a prevented readmission, and no CMS savings are estimated.")
    st.divider()
    st.subheader("Can the team handle those alerts?")
    st.caption("Illustrative staffing calculator. All inputs are user-defined assumptions, not measured hospital costs or staffing requirements.")
    a, b, d = st.columns(3)
    with a:
        discharges = st.number_input("Discharges in planning period", min_value=1, max_value=100000, value=100, step=10)
        minutes = st.number_input("Minutes per alert review", min_value=1, max_value=240, value=15)
    with b:
        staff = st.number_input("Staff available for reviews", min_value=1, max_value=1000, value=2)
        hours = st.number_input("Review hours per staff member", min_value=0.0, max_value=168.0, value=3.0, step=0.5)
    with d:
        rate = st.number_input("Assumed hourly staffing cost ($)", min_value=0.0, max_value=1000.0, value=40.0, step=5.0)
    expected_alerts = discharges * float(row.alert_rate)
    required_hours = expected_alerts * minutes / 60
    available_hours = staff * hours
    capacity = int(available_hours * 60 / minutes)
    review_cost = required_hours * rate
    for col, label, value in zip(st.columns(4), ["Expected reviews", "Review hours needed", "Available review slots", "Estimated review labor"], [f"{expected_alerts:.1f}", f"{required_hours:.1f}", f"{capacity:,}", f"${review_cost:,.2f}"]):
        col.metric(label, value)
    if required_hours > available_hours:
        st.warning(f"Estimated workload exceeds available review time by {required_hours-available_hours:.1f} staff-hours.")
    else:
        st.success(f"Estimated workload fits the assumed capacity, with {available_hours-required_hours:.1f} staff-hours remaining.")
    st.caption("This extrapolates the historical validation alert rate to a hypothetical planning period. Expected counts may be fractional; review labor is not net financial impact or savings. Other care duties, actual staffing costs and local model performance are not included.")
    st.divider()
    st.subheader("Historical readmission trends")
    ages = pd.DataFrame(r["age_summary"]).set_index("age")
    st.bar_chart(ages["rate_pct"], y_label="Observed rate (%)")
    st.caption("SQL aggregation of eligible historical encounters, not national estimates.")

elif page == 'How the AI works':
    st.title('How reliable is the AI?')
    st.markdown('A model can help prioritize a review without being right every time. Here is how it performed on historical cases it had never seen.')
    for col, label, val in zip(st.columns(3), ['Early readmissions identified', 'False alerts', 'Early readmissions missed'], [t['tp'], t['fp'], t['fn']]):
        col.metric(label, f'{val:,}')
    st.caption('Independent test set of 19,802 historical encounters. An alert does not mean a readmission was prevented.')
    st.subheader('Four-model comparison · validation')
    st.dataframe(pd.DataFrame(r['validation']).round(4),hide_index=True,use_container_width=True)
    st.info('Synthetic augmentation did not demonstrate a material advantage. Real-only XGBoost selected provisionally for this release.')
    st.subheader('Independent historical holdout')
    for col,label,val in zip(st.columns(4),['ROC-AUC','Average precision','Recall','Precision'],[t['roc_auc'],t['average_precision'],t['recall'],t['precision']]): col.metric(label,f'{val:.3f}')
    st.write(f"Brier score: {t['raw_brier']:.3f} before calibration; {t['brier']:.3f} after calibration (lower is better).")
    st.dataframe(pd.DataFrame([[t['tn'],t['fp']],[t['fn'],t['tp']]],index=['Actual negative','Actual positive'],columns=['Not flagged','Flagged']))
    a,b = st.columns(2)
    with a:
        st.subheader('Global feature contributions')
        st.bar_chart(pd.DataFrame(r['shap']).set_index('feature')['mean_abs_shap'],horizontal=True)
        st.caption('Mean absolute TreeSHAP on 2,000 held-out encounters.')
    with b:
        st.subheader('Subgroup performance')
        fairness = pd.DataFrame(r['fairness'])
        group = st.selectbox('Audit dimension',['race','gender','age'])
        st.dataframe(fairness[fairness.attribute==group].drop(columns='attribute').round(3),hide_index=True)
        st.caption('Descriptive results for groups with at least 100 encounters and both outcomes. No fairness certification or causal conclusion.')
    st.warning('Historical 1999–2008 data; limited discrimination, potential proxy bias, no contemporary external validation. Not a clinical product.')

else:
    st.title('Connect to another system')
    st.markdown('See how another healthcare system could send fictional encounter details and receive a structured model result.')
    case = st.selectbox('Fictional encounter', list(st.session_state.cases))
    row = st.session_state.cases[case]
    p = float(predict([row])[0])
    a,b = st.columns(2)
    with a:
        st.subheader('Request · POST /predict')
        st.json(row)
    with b:
        st.subheader('Response · RiskAssessment')
        st.json(risk_assessment(case,p))
    st.code('uvicorn api:app --reload\n# Open http://127.0.0.1:8000/docs',language='bash')
    st.caption('FHIR-shaped demonstration only; not connected to an EHR or validated against an implementation guide.')
