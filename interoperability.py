# Illustrative FHIR R4 RiskAssessment resource, not a certified integration.
def risk_assessment(case_id, probability):
    return {
        'resourceType':'RiskAssessment',
        'id':f'risk-{case_id.lower()}',
        'status':'final',
        'subject':{'reference':f'Patient/{case_id}'},
        'method':{'text':'CarePredict research prototype, calibrated XGBoost'},
        'prediction':[{'outcome':{'text':'Recorded readmission in less than 30 days'},'probabilityDecimal':round(float(probability),6)}],
        'note':[{'text':'Fictional encounter; historical research model. Not for clinical use.'}]
    }
