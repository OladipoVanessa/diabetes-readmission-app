import pandas as pd
import numpy as np
import json
import sys
from pathlib import Path
from sklearn.metrics import brier_score_loss
from analytics import age_summary
from xgboost import DMatrix

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)
from xgboost import XGBClassifier

from preprocess import load_data, clean_data
from features import engineer_features
from synthetic import generate_synthetic_data


raw = load_data(sys.argv[1]) if len(sys.argv) > 1 else load_data()
df = engineer_features(clean_data(raw))

from features import NUMERIC as numeric_features, CATEGORICAL as categorical_features

X = df[numeric_features + categorical_features]
y = df["readmitted_30"]
groups = df["patient_nbr"]

split = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

dev_idx, test_idx = next(split.split(X, y, groups))

validation_split = GroupShuffleSplit(
    n_splits=1,
    test_size=0.25,
    random_state=42
)

train_pos, val_pos = next(
    validation_split.split(
        X.iloc[dev_idx],
        y.iloc[dev_idx],
        groups.iloc[dev_idx]
    )
)

train_idx = dev_idx[train_pos]
val_idx = dev_idx[val_pos]

X_train = X.iloc[train_idx]
y_train = y.iloc[train_idx]

X_val = X.iloc[val_idx]
y_val = y.iloc[val_idx]

train_patients = set(groups.iloc[train_idx])
val_patients = set(groups.iloc[val_idx])
test_patients = set(groups.iloc[test_idx])

assert train_patients.isdisjoint(val_patients)
assert train_patients.isdisjoint(test_patients)
assert val_patients.isdisjoint(test_patients)

print("Training encounters:", len(train_idx))
print("Validation encounters:", len(val_idx))
print("Testing encounters:", len(test_idx))
print("Patient overlap: 0")

preprocessor = ColumnTransformer([
    ("numeric", StandardScaler(), numeric_features),
    ("categorical", OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    ), categorical_features)
])

class_weight = (
    (y_train == 0).sum() / (y_train == 1).sum()
)

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000
    ),

    "Balanced Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ),

    "XGBoost": XGBClassifier(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.1,
        scale_pos_weight=class_weight,
        eval_metric="aucpr",
        random_state=42,
        n_jobs=2
    )
}

synthetic = generate_synthetic_data(df.iloc[train_idx])

X_augmented = pd.concat(
    [X_train, synthetic[X_train.columns]],
    ignore_index=True
)

y_augmented = pd.concat(
    [y_train, synthetic["readmitted_30"]],
    ignore_index=True
)

models["XGBoost + Synthetic"] = clone(models["XGBoost"])

print("\nSynthetic encounters:", len(synthetic))
print("Augmented training encounters:", len(X_augmented))

results = []
fitted_models = {}

for name, model in models.items():
    print(f"\nTraining {name}...")

    pipeline = Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("model", model)
    ])

    if name == "XGBoost + Synthetic":
        pipeline.fit(X_augmented, y_augmented)
    else:
        pipeline.fit(X_train, y_train)

    fitted_models[name] = pipeline

    predictions = pipeline.predict(X_val)
    probabilities = pipeline.predict_proba(X_val)[:, 1]

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_val, predictions),
        "Precision": precision_score(
            y_val, predictions, zero_division=0
        ),
        "Recall": recall_score(y_val, predictions),
        "F1": f1_score(y_val, predictions),
        "ROC-AUC": roc_auc_score(y_val, probabilities),
        "Average Precision": average_precision_score(
            y_val, probabilities
        )
    })

results_df = pd.DataFrame(results)

print("\nValidation results:")
print(results_df.round(4).to_string(index=False))

selected_model = fitted_models["XGBoost"]
scores = selected_model.predict_proba(X_val)[:, 1]

threshold_results = []

for threshold in [0.30, 0.40, 0.50, 0.60, 0.70, 0.80]:
    predictions = (scores >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_val, predictions, labels=[0, 1]
    ).ravel()

    threshold_results.append({
        "Threshold": threshold,
        "Alerts": tp + fp,
        "True Positives": tp,
        "False Positives": fp,
        "Missed Readmissions": fn,
        "Alert Rate": predictions.mean(),
        "Precision": precision_score(
            y_val, predictions, zero_division=0
        ),
        "Recall": recall_score(y_val, predictions),
        "F1": f1_score(y_val, predictions)
    })

threshold_df = pd.DataFrame(threshold_results)

print("\nThreshold Analysis:")
print(threshold_df.round(4).to_string(index=False))

# Separate calibration and workload-policy groups within validation.
cal_split = GroupShuffleSplit(n_splits=1, test_size=.5, random_state=73)
cal_pos, policy_pos = next(cal_split.split(X_val, y_val, groups.iloc[val_idx]))

def logits(p):
    p = np.clip(p, 1e-6, 1-1e-6)
    return np.log(p/(1-p)).reshape(-1,1)

calibrator = LogisticRegression(C=1e6, max_iter=1000)
calibrator.fit(logits(scores[cal_pos]), y_val.iloc[cal_pos])

def calibrated(p):
    return calibrator.predict_proba(logits(p))[:,1]

policy_scores = calibrated(scores[policy_pos])
threshold = float(np.quantile(policy_scores,.75))
X_test = X.iloc[test_idx]
y_test = y.iloc[test_idx]
raw_test = selected_model.predict_proba(X_test)[:,1]
test_scores = calibrated(raw_test)

def metrics(y, p, cutoff):
    pred = (p >= cutoff).astype(int)
    tn,fp,fn,tp = confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(n=len(y), threshold=float(cutoff), alerts=int(tp+fp), tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn), alert_rate=float(pred.mean()), accuracy=float(accuracy_score(y,pred)), precision=float(precision_score(y,pred,zero_division=0)), recall=float(recall_score(y,pred)), f1=float(f1_score(y,pred)), roc_auc=float(roc_auc_score(y,p)), average_precision=float(average_precision_score(y,p)), brier=float(brier_score_loss(y,p)))

policy = [metrics(y_val.iloc[policy_pos],policy_scores,t) for t in sorted(set([.05,.10,.15,.20,.25,.30,threshold]))]
final = metrics(y_test,test_scores,threshold)
final['raw_brier'] = float(brier_score_loss(y_test,raw_test))

fairness = []
for field in ['race','gender','age']:
    values = df.iloc[test_idx][field].to_numpy()
    for group in sorted(set(values)):
        mask = values==group
        if mask.sum()<100 or y_test.iloc[np.flatnonzero(mask)].nunique()<2:
            continue
        m = metrics(y_test.iloc[np.flatnonzero(mask)],test_scores[mask],threshold)
        fairness.append(dict(attribute=field,group=group,n=m['n'],prevalence=float(y_test.iloc[np.flatnonzero(mask)].mean()),recall=m['recall'],precision=m['precision'],alert_rate=m['alert_rate']))

prep = selected_model.named_steps['preprocessor']
model = selected_model.named_steps['model']
columns = list(prep.get_feature_names_out())
mat = prep.transform(X_test.iloc[:2000])
contrib = model.get_booster().predict(DMatrix(mat),pred_contribs=True)[:,:-1]
importance = sorted([dict(feature=c,mean_abs_shap=float(v)) for c,v in zip(columns,np.abs(contrib).mean(axis=0))],key=lambda x:x['mean_abs_shap'],reverse=True)[:15]

folder = Path(__file__).resolve().parent / 'artifacts'
folder.mkdir(exist_ok=True)
model.save_model(folder/'readmission_model.json')
scaler = prep.named_transformers_['numeric']
encoder = prep.named_transformers_['categorical']
params = dict(numeric=numeric_features,categorical=categorical_features,mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),categories=[a.tolist() for a in encoder.categories_],encoded_features=columns,calibration_coef=float(calibrator.coef_[0,0]),calibration_intercept=float(calibrator.intercept_[0]),threshold=threshold)
(folder/'preprocessing.json').write_text(json.dumps(params,indent=2))
report = dict(cohort=dict(raw=len(raw),eligible=len(df),patients=int(df.patient_nbr.nunique()),readmissions=int(y.sum()),rate=float(y.mean()),excluded=len(raw)-len(df)),split=dict(train=len(train_idx),validation=len(val_idx),calibration=len(cal_pos),policy=len(policy_pos),test=len(test_idx),patient_overlap=0),validation=results,raw_thresholds=threshold_results,policy=policy,test=final,fairness=fairness,shap=importance,age_summary=age_summary(df))
(folder/'evaluation.json').write_text(json.dumps(report,indent=2,default=lambda v:v.item()))
print('\nFinal real-data holdout (calibrated):')
print(pd.Series(final).to_string())
print('\nSaved release artifacts:',folder)
