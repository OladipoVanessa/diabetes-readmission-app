import json
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from api import app
from demo import CASES, DemoEncounter
from features import engineer_features
from predict import predict, transform, load_release, explain, ARTIFACTS
from interoperability import risk_assessment

client = TestClient(app)

def test_features():
    df = engineer_features(pd.DataFrame([CASES['DEMO-002']]))
    assert df.total_visits.iloc[0] == 5
    assert df.age_group_numeric.iloc[0] == 85
    assert df.had_prior_visit.iloc[0] == 1

def test_model_schema_and_scores():
    rows = list(CASES.values())
    for row in rows: DemoEncounter(**row)
    config, model = load_release()
    assert transform(rows).shape == (len(rows), model.num_features())
    p = predict(rows)
    assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
    assert len(explain(rows[0])) == len(config['encoded_features'])

def test_api_prediction():
    row = CASES['DEMO-001']
    res = client.post('/predict',json=row)
    assert res.status_code == 200
    assert np.isclose(res.json()['estimated_probability'],predict([row])[0])
    assert client.post('/predict',json=dict(row,time_in_hospital=0)).status_code == 422
    assert client.post('/predict',json=dict(row,patient_name='not allowed')).status_code == 422

def test_fhir():
    res = client.post('/fhir/risk-assessment',json=CASES['DEMO-001'])
    assert res.status_code == 200
    assert res.json()['resourceType'] == 'RiskAssessment'
    assert 0<=res.json()['prediction'][0]['probabilityDecimal']<=1

def test_report():
    r = json.loads((ARTIFACTS/'evaluation.json').read_text())
    assert r['split']['patient_overlap']==0
    assert sum(r['split'][k] for k in ['train','validation','test'])==r['cohort']['eligible']
    assert sum(r['test'][k] for k in ['tp','fp','tn','fn'])==r['split']['test']
