# All cases are invented, not records from the historical dataset.
from pydantic import BaseModel, Field, ConfigDict
from typing import Literal

class DemoEncounter(BaseModel):
    model_config = ConfigDict(extra='forbid')
    age: Literal['[0-10)','[10-20)','[20-30)','[30-40)','[40-50)','[50-60)','[60-70)','[70-80)','[80-90)','[90-100)']
    time_in_hospital: int = Field(ge=1,le=14)
    num_lab_procedures: int = Field(ge=0,le=132)
    num_procedures: int = Field(ge=0,le=6)
    num_medications: int = Field(ge=1,le=81)
    number_diagnoses: int = Field(ge=1,le=16)
    number_inpatient: int = Field(ge=0,le=21)
    number_outpatient: int = Field(ge=0,le=42)
    number_emergency: int = Field(ge=0,le=76)
    admission_type_id: Literal[1,2,3]
    discharge_disposition_id: Literal[1,3,6]
    admission_source_id: Literal[1,2,4,7]
    A1Cresult: Literal['None','Norm','>7','>8']
    max_glu_serum: Literal['None','Norm','>200','>300']
    insulin: Literal['No','Up','Down','Steady']
    change: Literal['Ch','No']
    diabetesMed: Literal['Yes','No']

BASE = dict(age='[60-70)',time_in_hospital=4,num_lab_procedures=40,num_procedures=1,num_medications=12,number_diagnoses=5,number_inpatient=0,number_outpatient=0,number_emergency=0,admission_type_id=1,discharge_disposition_id=1,admission_source_id=7,A1Cresult='None',max_glu_serum='None',insulin='Steady',change='No',diabetesMed='Yes')
CASES = {
    'DEMO-001': dict(BASE),
    'DEMO-002': dict(BASE,age='[80-90)',time_in_hospital=11,number_inpatient=5,num_medications=25,number_diagnoses=9,discharge_disposition_id=3,A1Cresult='>8'),
    'DEMO-003': dict(BASE,age='[40-50)',time_in_hospital=2,admission_type_id=3,admission_source_id=1,num_medications=6,insulin='No'),
    'DEMO-004': dict(BASE,age='[70-80)',number_inpatient=3,number_emergency=2,discharge_disposition_id=6,change='Ch'),
    'DEMO-005': dict(BASE,age='[50-60)',time_in_hospital=6,number_outpatient=4,A1Cresult='>7'),
    'DEMO-006': dict(BASE,age='[90-100)',time_in_hospital=9,num_medications=23,number_diagnoses=8,number_inpatient=2,discharge_disposition_id=3),
}
