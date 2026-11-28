from fastapi import FastAPI
from demo import DemoEncounter
from predict import predict, load_release
from interoperability import risk_assessment

app = FastAPI(title='CarePredict Demo API',version='1.0',description='Fictional cases only. Research prototype, not for clinical use.')

@app.get('/health')
def health():
    return {'status':'ok','mode':'demo'}

@app.post('/predict')
def score(encounter: DemoEncounter):
    probability = float(predict([encounter.model_dump()])[0])
    threshold = load_release()[0]['threshold']
    return {'estimated_probability':probability,'threshold':threshold,'flagged':probability>=threshold,'disclaimer':'Fictional use only; not clinically validated.'}

@app.post('/fhir/risk-assessment')
def fhir(encounter: DemoEncounter):
    probability = float(predict([encounter.model_dump()])[0])
    return risk_assessment('DEMO-API',probability)
