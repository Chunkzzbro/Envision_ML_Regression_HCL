import pickle
import pandas as pd
import numpy as np
import os, sys
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from utils.config import MODEL_PATH
from utils.logger import get_logger

logger = get_logger("api")
app = FastAPI(title="Rossmann Sales Forecast API")

model_data = None

@app.on_event("startup")
def load_model():
    global model_data
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, "rb") as f:
            model_data = pickle.load(f)
        logger.info("Model loaded with %d features", len(model_data["features"]))
    else:
        logger.error("Model file not found: %s", MODEL_PATH)

class PredictionRequest(BaseModel):
    Store: int = 1
    DayOfWeek: int = 5
    Open: int = 1
    Promo: int = 1
    StateHoliday: int = 0
    SchoolHoliday: int = 0
    StoreType: int = 3
    Assortment: int = 1
    CompetitionDistance: float = 1270.0
    CompetitionOpenSinceMonth: float = 9.0
    CompetitionOpenSinceYear: float = 2008.0
    Promo2: int = 0
    Promo2SinceWeek: float = 0.0
    Promo2SinceYear: float = 0.0
    Year: int = 2015
    Month: int = 7
    Day: int = 31
    WeekOfYear: int = 31
    IsWeekend: int = 0
    IsMonthStart: int = 0
    IsMonthEnd: int = 1
    Promo2Active: int = 0
    PromoCombo: int = 1
    CompetitionOpen: float = 82.0
    CompetitionDistanceLog: float = 7.15

class PredictionResponse(BaseModel):
    prediction: float
    store: int

@app.post("/predict", response_model=PredictionResponse)
def predict(req: PredictionRequest):
    if model_data is None:
        raise HTTPException(500, "Model not loaded")
    features = model_data["features"]
    row = {f: getattr(req, f, 0) for f in features}
    X = pd.DataFrame([row])[features]
    pred = float(model_data["model"].predict(X)[0])
    logger.info("Prediction: Store=%d, Sales=%.1f", req.Store, pred)
    return PredictionResponse(prediction=round(pred, 2), store=req.Store)

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model_data is not None}
