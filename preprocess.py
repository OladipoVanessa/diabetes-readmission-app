from pathlib import Path
import pandas as pd
DATA_PATH = Path(__file__).resolve().parent / 'data' / 'diabetic_data.csv'
EXCLUDED_DISPOSITIONS = [11,13,14,19,20,21]

def load_data(path=DATA_PATH):
    return pd.read_csv(path, keep_default_na=False, na_values=['?'], dtype={c:'string' for c in ['payer_code','diag_1','diag_2','diag_3']})

def clean_data(df):
    df = df.loc[~df.discharge_disposition_id.isin(EXCLUDED_DISPOSITIONS)].copy()
    df = df.drop(columns=['weight'])
    cols = ['race','payer_code','medical_specialty','diag_1','diag_2','diag_3']
    df[cols] = df[cols].fillna('Unknown')
    df['gender'] = df['gender'].replace('Unknown/Invalid','Unknown')
    df['readmitted_30'] = (df['readmitted'] == '<30').astype(int)
    return df

if __name__ == '__main__':
    raw = load_data()
    cleaned = clean_data(raw)
    print(f'Original encounters: {len(raw):,}\nEligible encounters: {len(cleaned):,}\nEarly readmission rate: {cleaned.readmitted_30.mean():.2%}')
