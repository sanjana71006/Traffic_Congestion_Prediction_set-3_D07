from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = Path("models/best_model.pkl")
app = FastAPI(title="Traffic Congestion Prediction API")
model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None

class TrafficInput(BaseModel):
    hour_of_day: int = Field(ge=0, le=23)
    day_type: str
    rainfall_mm: float = Field(ge=0)
    vehicle_count: int = Field(ge=0)
    road_type: str
    signal_wait_seconds: float = Field(ge=0)

@app.get("/")
def home():
    return {"message": "Traffic Congestion Prediction API"}

@app.post("/predict")
def predict(data: TrafficInput):
    if model is None:
        raise HTTPException(status_code=503, detail="Train the model first using python -m src.train")
    row = pd.DataFrame([data.model_dump()])
    result = model.predict(row)[0]
    return {"congestion_level": str(result)}
