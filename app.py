from pathlib import Path
import json
import pandas as pd
import streamlit as st
from demo import CASES, DemoEncounter
from predict import predict, explain, load_release
from interoperability import risk_assessment

st.set_page_config(page_title='CarePredict | Readmission analytics',page_icon='🏥',layout='wide')
ROOT = Path(__file__).resolve().parent

@st.cache_data
def evaluation():
    return json.loads((ROOT/'artifacts/evaluation.json').read_text())

r = evaluation()
c = r['cohort']
t = r['test']
config, _ = load_release()
st.sidebar.title('CarePredict')
st.sidebar.caption('Healthcare operations · research prototype')
page = st.sidebar.radio('Workspace',['Overview','Care coordination','Model governance','Interoperability'])
st.sidebar.divider()
st.sidebar.warning('Educational demonstration. Fictional cases only. Not for clinical decisions.')
st.caption('CARE OPERATIONS / ANALYTICS WORKSPACE')

if page == 'Overview':
    st.title('Readmission intelligence')
    st.markdown('Explore historical readmissions, model performance and simulated discharge-review workload.')
    cols = st.columns(4)
    for col,label,value in zip(cols,['Eligible encounters','Unique patients','Early readmissions','Observed rate'],[f"{c['eligible']:,}",f"{c['patients']:,}",f"{c['readmissions']:,}",f"{c['rate']:.2%}"]):
        col.metric(label,value)
    st.divider()
    left,right = st.columns([1.4,1])
    ages = pd.DataFrame(r['age_summary']).set_index('age')
    with left:
        st.subheader('Historical readmission rate by age')
        st.bar_chart(ages['rate_pct'],y_label='Rate (%)')
        st.caption('SQL aggregation of eligible historical encounters, not national estimates.')
    with right:
        st.subheader('Model at a glance')
        st.metric('Held-out ROC-AUC',f"{t['roc_auc']:.3f}")
        st.metric('Held-out average precision',f"{t['average_precision']:.3f}")
        st.metric('Held-out alert rate',f"{t['alert_rate']:.1%}")
        st.caption('19,802 held-out encounters; no patient overlap. The alert policy is illustrative.')
    st.subheader('Workload scenario')
    policy = pd.DataFrame(r['policy'])
    cutoffs = policy.threshold.tolist()
    cutoff = st.select_slider('Calibrated threshold (validation policy set)',options=cutoffs,value=config['threshold'],format_func=lambda x:f'{x:.1%}')
    row = policy.loc[policy.threshold==cutoff].iloc[0]
    for col,label,val in zip(st.columns(4),['Flagged','Correctly flagged','False alerts','Missed readmissions'],[row.alerts,row.tp,row.fp,row.fn]):
        col.metric(label,f'{int(val):,}')
    st.caption('Retrospective simulation on a validation subset. Flags are not prevented readmissions; no estimated CMS savings.')

elif page == 'Care coordination':
    st.title('Discharge review queue')
    st.caption('All six encounters are fictional. Status is retained only for this browser session.')
    if 'reviewed' not in st.session_state: st.session_state.reviewed = []
    scores = predict(list(CASES.values()))
    rows = pd.DataFrame({'Case':list(CASES),'Age group':[p['age'] for p in CASES.values()],'Model estimate':scores,'Flagged':scores>=config['threshold']})
    rows['Status'] = rows.Case.map(lambda k:'Reviewed' if k in st.session_state.reviewed else 'Pending')
    st.dataframe(rows.sort_values('Model estimate',ascending=False),hide_index=True,use_container_width=True,column_config={'Model estimate':st.column_config.NumberColumn(format='%.3f')})
    case = st.selectbox('Inspect encounter',list(CASES))
    row = CASES[case]
    p = float(predict([row])[0])
    a,b = st.columns([1,2])
    with a:
        st.metric('Model estimate',f'{p:.1%}')
        st.write('Flagged for demo review' if p>=config['threshold'] else 'Below demo threshold')
        if st.button('Mark reviewed',key=case):
            if case not in st.session_state.reviewed: st.session_state.reviewed.append(case)
            st.rerun()
        st.download_button('Export simulated FHIR result',json.dumps(risk_assessment(case,p),indent=2),file_name=f'{case}.json',mime='application/json')
    with b:
        st.subheader('Model factors')
        st.bar_chart(explain(row).head(10).set_index('feature')['contribution'],horizontal=True)
        st.caption('TreeSHAP contributions to uncalibrated model log-odds; associations, not causes.')
        with st.expander('Encounter inputs'): st.json(row)
    with st.expander('Try a fictional scenario'):
        with st.form('scenario'):
            x = dict(row)
            x['time_in_hospital'] = st.number_input('Length of stay (days)',1,14,row['time_in_hospital'])
            x['number_inpatient'] = st.number_input('Previous inpatient visits',0,21,row['number_inpatient'])
            x['number_emergency'] = st.number_input('Previous emergency visits',0,76,row['number_emergency'])
            x['A1Cresult'] = st.selectbox('A1C category',['None','Norm','>7','>8'],index=['None','Norm','>7','>8'].index(row['A1Cresult']))
            submit = st.form_submit_button('Evaluate scenario')
        if submit:
            checked = DemoEncounter(**x)
            st.metric('Scenario estimate',f'{float(predict([checked.model_dump()])[0]):.1%}')
            st.caption('Changing inputs is not a causal intervention or treatment recommendation.')

elif page == 'Model governance':
    st.title('Validation and responsible AI')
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
    st.title('Interoperability sandbox')
    st.markdown('Explore a simulated REST prediction request and a FHIR R4 RiskAssessment-shaped response.')
    case = st.selectbox('Fictional encounter',list(CASES))
    p = float(predict([CASES[case]])[0])
    a,b = st.columns(2)
    with a:
        st.subheader('Request · POST /predict')
        st.json(CASES[case])
    with b:
        st.subheader('Response · RiskAssessment')
        st.json(risk_assessment(case,p))
    st.code('uvicorn api:app --reload\n# Open http://127.0.0.1:8000/docs',language='bash')
    st.caption('FHIR-shaped demonstration only; not connected to an EHR or validated against an implementation guide.')
