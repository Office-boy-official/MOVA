"""
Aim: Deploy the trained Iris Random Forest model as a FastAPI REST service
to serve real-time species predictions.
"""

from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
from sklearn.datasets import load_iris


MODEL_PATH = Path(__file__).resolve().parent / "trained_model.joblib"
FEATURE_COLUMNS = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)",
]

model = joblib.load(MODEL_PATH)
species_names = load_iris().target_names


class FlowerInput(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float


app = FastAPI(title="Iris Species Prediction API")


@app.get("/")
def home() -> dict[str, str]:
    return {"message": "Iris prediction API is running. Send POST requests to /predict/"}


@app.post("/predict/")
def predict(flower: FlowerInput) -> dict[str, str]:
    input_data = pd.DataFrame(
        [[flower.sepal_length, flower.sepal_width, flower.petal_length, flower.petal_width]],
        columns=FEATURE_COLUMNS,
    )
    prediction = model.predict(input_data)[0]
    return {"predicted_species": str(species_names[prediction])}
