# Pipeline Validation Workflow

Step 1
Run preprocessing pipeline

Expected
processed dataset generated

Step 2
Train baseline model

Expected
model.pkl generated

Step 3
Run evaluation

Expected metrics

RMSE < baseline  
MAE < baseline

Step 4
Start API

Command
uvicorn api.app:app --reload

Step 5
Test prediction endpoint

POST /predict

Expected output

{
 "prediction": numeric_value
}