NUMERIC = ['age_group_numeric','time_in_hospital','num_lab_procedures','num_procedures','num_medications','number_diagnoses','number_inpatient','number_outpatient','number_emergency','total_visits','had_prior_visit','procedure_per_day']
CATEGORICAL = ['admission_type_id','discharge_disposition_id','admission_source_id','A1Cresult','max_glu_serum','insulin','change','diabetesMed']
FEATURES = NUMERIC + CATEGORICAL

def engineer_features(df):
    df = df.copy()
    df['total_visits'] = df.number_inpatient + df.number_outpatient + df.number_emergency
    df['had_prior_visit'] = (df.number_inpatient > 0).astype(int)
    df['procedure_per_day'] = df.num_procedures / df.time_in_hospital.clip(lower=1)
    df['age_group_numeric'] = df.age.str.extract(r'\[(\d+)-')[0].astype(int) + 5
    return df

if __name__ == '__main__':
    from preprocess import load_data, clean_data
    print(engineer_features(clean_data(load_data()))[NUMERIC].describe())
