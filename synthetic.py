import random
import pandas as pd
from features import engineer_features

def generate_synthetic_data(training_rows, n=500):
    rng = random.Random(42)
    records = []
    donors = training_rows[['number_diagnoses','max_glu_serum']].sample(n=n,replace=True,random_state=42).to_dict('records')
    for donor in donors:
        p = dict(age=rng.choice(['[60-70)','[70-80)','[80-90)','[90-100)']),time_in_hospital=rng.randint(4,14),num_lab_procedures=rng.randint(20,80),num_procedures=rng.randint(0,6),num_medications=rng.randint(10,30),number_outpatient=rng.randint(0,10),number_inpatient=rng.randint(0,7),number_emergency=rng.randint(0,5),admission_type_id=rng.choice([1,2,3]),discharge_disposition_id=rng.choice([1,3,5,6]),admission_source_id=rng.choice([1,2,4,7]),A1Cresult=rng.choice(['Norm','>7','>8']),diabetesMed=rng.choice(['Yes','No']),insulin=rng.choice(['No','Up','Down','Steady']),change=rng.choice(['Ch','No']),**donor)
        probability = .12 + (.10 if p['age'] in ['[80-90)','[90-100)'] else .05 if p['age']=='[70-80)' else 0)
        probability += .08*(p['time_in_hospital']>8) + .15*(p['number_inpatient']>2) + .10*(p['A1Cresult']=='>8') + .12*(p['discharge_disposition_id']!=1)
        p['readmitted_30'] = int(rng.random()<probability)
        records.append(p)
    return engineer_features(pd.DataFrame(records))
