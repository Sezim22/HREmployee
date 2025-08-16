from fastapi import FastAPI
import joblib
import uvicorn
from pydantic import BaseModel

hremployee_app = FastAPI()

scaler = joblib.load('scaler_logHRE (1).pkl')
model = joblib.load('model_logHRE.pkl')

jobRole =['Healthcare Representative', 'Human Resources', 'Laboratory Technician', 'Manager', 'Manufacturing Director', 'Research Director', 'Research Scientist', 'Sales Executive', 'Sales Representative']
overTime = ['No', 'Yes']

class HRESchema(BaseModel):
    MonthlyIncome: int
    DistanceFromHome: int
    JobSatisfaction: int
    Age: int
    EnvironmentSatisfaction: int
    YearsAtCompany: int
    WorkLifeBalance: int
    JobRole: str
    OverTime: str

@hremployee_app.post('/predict/')
async def predict(hre: HRESchema):
    hre_dict = hre.dict()

    jobRole1 = hre_dict.pop('JobRole')
    jobRole0_1 = [ 1 if jobRole1 == i else 0 for i in jobRole]



    overTime1 = hre_dict.pop('OverTime')
    overTime0_1 = [1 if overTime1 == i else 0 for i in overTime]

    features = list(hre_dict.values()) + jobRole0_1 + overTime0_1

    scaled_data = scaler.transform([features])
    pred = model.predict(scaled_data)[0]
    return {"prediction": "Yes" if pred == 1 else "No"}





if __name__ == '__main__':
    uvicorn.run(hremployee_app, host='127.0.0.1', port=9090)
