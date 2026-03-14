import os, sys, pickle
import pytest
import pandas as pd
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from utils.config import MODEL_PATH

class TestModelFile:
    def test_model_exists(self):
        assert os.path.exists(MODEL_PATH)

    def test_model_loadable(self):
        with open(MODEL_PATH, "rb") as f:
            data = pickle.load(f)
        assert "model" in data
        assert "features" in data

    def test_model_predicts(self):
        with open(MODEL_PATH, "rb") as f:
            data = pickle.load(f)
        X = pd.DataFrame([{f: 1.0 for f in data["features"]}])
        pred = data["model"].predict(X)
        assert len(pred) == 1
        assert isinstance(float(pred[0]), float)

class TestAPIImport:
    def test_fastapi_imports(self):
        from fastapi import FastAPI
        from pydantic import BaseModel

    def test_app_importable(self):
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
        from api.app import app
        assert app is not None
