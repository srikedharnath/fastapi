from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

# Load trained model
model = joblib.load("model.pkl")

# Create FastAPI app
app = FastAPI()

# Input schema
class StudentData(BaseModel):
    hours_studied: float
    attendance: float

# Home route
@app.get("/")
def home():
    return {"message": "Logistic Regression API is Running"}

# Prediction route
@app.post("/predict")
def predict(data: StudentData):

    input_data = np.array([
        [data.hours_studied, data.attendance]
    ])

    prediction = model.predict(input_data)[0]

    result = "Pass" if prediction == 1 else "Fail"

    return {
        "prediction": result
    }