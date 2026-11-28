import json
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from xgboost import Booster, DMatrix
from features import engineer_features

ARTIFACTS = Path(__file__).resolve().parent / 'artifacts'

@lru_cache(maxsize=1)
def load_release():
    config = json.loads((ARTIFACTS/'preprocessing.json').read_text())
    model = Booster()
    model.load_model(ARTIFACTS/'readmission_model.json')
    model.set_param({'nthread': 2})
    return config, model

def transform(rows):
    config, _ = load_release()
    df = engineer_features(pd.DataFrame(rows))
    numeric = df[config['numeric']].to_numpy(dtype=float)
    numeric = (numeric - np.array(config['mean'])) / np.array(config['scale'])
    blocks = [numeric]
    for col, categories in zip(config['categorical'], config['categories']):
        blocks.append((df[col].to_numpy()[:,None] == np.array(categories)[None,:]).astype(float))
    return np.concatenate(blocks, axis=1)

def predict(rows):
    config, model = load_release()
    matrix = DMatrix(transform(rows))
    raw = np.clip(model.predict(matrix), 1e-6, 1-1e-6)
    logits = np.log(raw/(1-raw))
    probabilities = 1/(1+np.exp(-(config['calibration_coef']*logits+config['calibration_intercept'])))
    return probabilities

def explain(row):
    config, model = load_release()
    values = model.predict(DMatrix(transform([row])),pred_contribs=True)[0,:-1]
    return pd.DataFrame({'feature':config['encoded_features'],'contribution':values}).sort_values('contribution',key=lambda x:x.abs(),ascending=False)
