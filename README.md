# Rossmann Store Sales Forecasting

### HCL Hackathon — Machine Learning Pipeline

## Overview

This project implements an **end-to-end machine learning pipeline** for forecasting daily sales of Rossmann retail stores. The system predicts store revenue based on store characteristics, promotions, competition, and calendar features.

The project covers the **complete ML lifecycle**:

Data ingestion → preprocessing → exploratory analysis → feature engineering → feature selection → model training → hyperparameter tuning → evaluation → deployment via API and dashboard.

The final system provides **real-time predictions** through a REST API and an interactive web dashboard.

---

# Problem Statement

Retail companies must predict store sales accurately in order to manage inventory, staffing, and marketing campaigns.

Rossmann operates over **1,000 stores** and needs accurate forecasts for daily revenue.

Goal:

Predict **daily sales for each store** using historical sales data and store metadata.

---

# Dataset

Dataset used: Rossmann Store Sales dataset.

### train.csv

Rows: **1,017,209**

Columns:

| Column        | Description                     |
| ------------- | ------------------------------- |
| Store         | Store ID                        |
| DayOfWeek     | Day of week (1–7)               |
| Date          | Calendar date                   |
| Sales         | Daily revenue (target variable) |
| Customers     | Number of customers             |
| Open          | Store open flag                 |
| Promo         | Promotion active                |
| StateHoliday  | Public holiday                  |
| SchoolHoliday | School holiday                  |

---

### store.csv

Rows: **1,115**

Columns:

| Column                    | Description                    |
| ------------------------- | ------------------------------ |
| Store                     | Store ID                       |
| StoreType                 | Store category                 |
| Assortment                | Product assortment level       |
| CompetitionDistance       | Distance to nearest competitor |
| CompetitionOpenSinceMonth | Month competitor opened        |
| CompetitionOpenSinceYear  | Year competitor opened         |
| Promo2                    | Continuous promotion program   |
| Promo2SinceWeek           | Week promotion started         |
| Promo2SinceYear           | Year promotion started         |
| PromoInterval             | Months promotion occurs        |

---

# Project Architecture

```
Raw Data
   ↓
Data Ingestion
   ↓
Data Preprocessing
   ↓
Exploratory Data Analysis
   ↓
Feature Engineering
   ↓
Feature Selection
   ↓
Model Training
   ↓
Hyperparameter Tuning
   ↓
Evaluation
   ↓
Deployment (API + Dashboard)
```

---

# Project Structure

```
rossmann-ml-hackathon

src/
 ├── ingestion/
 ├── preprocessing/
 ├── eda/
 ├── features/
 ├── feature_selection/
 ├── models/
 ├── tuning/
 ├── evaluation/
 ├── pipeline/
 └── utils/

api/
 └── app.py

ui/
 └── dashboard.py

tests/

data/
 ├── raw/
 ├── interim/
 └── processed/

models/
 └── sales_forecast_model.pkl
```

---

# Sprint Breakdown

## Sprint 1 — Data Ingestion

* Loaded train.csv and store.csv
* Merged datasets using Store ID
* Created centralized logging system
* Implemented ingestion unit tests

Output dataset:

```
1,017,209 rows
18 columns
```

---

## Sprint 2 — Data Preprocessing

Steps performed:

• Missing value handling
• Removal of closed stores and zero-sales rows
• Categorical feature encoding

Encoding:

| Feature      | Encoding                      |
| ------------ | ----------------------------- |
| StateHoliday | 0 / a / b / c → 0 / 1 / 2 / 3 |
| StoreType    | a / b / c / d → 1 / 2 / 3 / 4 |
| Assortment   | a / b / c → 1 / 2 / 3         |

Final dataset size after filtering:

**~844,000 rows**

---

## Sprint 3 — Exploratory Data Analysis

Performed analysis on:

• Sales distribution
• Seasonality patterns
• Promotion impact

Key insights:

* Sales distribution is right-skewed
* Promotions significantly increase revenue
* Sales vary strongly by day of week and season

---

## Sprint 4 — Feature Engineering

New features created to improve predictive power.

### Date features

```
Year
Month
Day
WeekOfYear
IsWeekend
IsMonthStart
IsMonthEnd
```

### Promotion features

```
Promo2Active
PromoCombo
```

### Competition features

```
CompetitionOpen
CompetitionDistanceLog
```

Total features used in modeling: **26**

---

## Sprint 5 — Feature Selection

Two techniques used.

### Correlation analysis

Removed features with correlation greater than **0.95**.

### Variance Inflation Factor (VIF)

Removed multicollinear features with **VIF > 10**.

Purpose:

Reduce redundancy and improve model stability.

---

# Model Training

Four models were evaluated.

| Model             | Type                |
| ----------------- | ------------------- |
| Linear Regression | Baseline regression |
| Random Forest     | Bagging ensemble    |
| XGBoost           | Gradient boosting   |
| LightGBM          | Gradient boosting   |

---

## Model Comparison

| Model             | RMSE   | MAE    | R²     | RMSPE  |
| ----------------- | ------ | ------ | ------ | ------ |
| Linear Regression | 2761.6 | 2012.7 | 0.2097 | 0.5041 |
| Random Forest     | 1481.9 | 1037.8 | 0.7724 | 0.2565 |
| XGBoost           | 957.6  | 673.5  | 0.9050 | 0.1699 |
| LightGBM          | 1361.1 | 980.7  | 0.8080 | 0.2450 |

Best baseline model: **XGBoost**

---

# Hyperparameter Tuning

Tuning performed using **RandomizedSearchCV**.

Search space included:

```
n_estimators
max_depth
learning_rate
subsample
colsample_bytree
min_child_weight
```

---

## Tuned Model Performance

| Model            | RMSE  | MAE   | R²         | RMSPE      |
| ---------------- | ----- | ----- | ---------- | ---------- |
| XGBoost (tuned)  | 673.3 | 460.5 | **0.9530** | **0.1200** |
| LightGBM (tuned) | 752.1 | 520.2 | 0.9414     | 0.1321     |

Final production model: **Tuned XGBoost**

---

# Evaluation Metrics

Four evaluation metrics were implemented.

### RMSE

Root Mean Squared Error.

Measures magnitude of prediction error.

---

### MAE

Mean Absolute Error.

Measures average prediction deviation.

---

### R² Score

Represents percentage of variance explained by the model.

Final model R²:

```
0.953
```

Meaning the model explains **95.3% of sales variation**.

---

### RMSPE

Root Mean Square Percentage Error.

Retail forecasting metric.

Final value:

```
0.120
```

---

# Deployment

The trained model is deployed through two interfaces.

## REST API

Implemented using **FastAPI**.

Endpoint:

```
POST /predict
```

Example request:

```json
{
 "Store":1,
 "Promo":1,
 "DayOfWeek":5
}
```

Response:

```json
{
 "prediction":5400
}
```

---

## Dashboard

Interactive dashboard built with **Streamlit**.

Users can:

* Select store features
* Configure promotions
* Enter calendar information
* Generate sales predictions

---

# Running the Project

### Install dependencies

```
pip install -r requirements.txt
```

---

### Train model

```
python src/pipeline/training_pipeline.py
```

---

### Start API server

```
uvicorn api.app:app --reload
```

---

### Start dashboard

```
streamlit run ui/dashboard.py
```

---

### Test API

Send request to:

```
POST http://localhost:8000/predict
```

---

# Final Results

Final tuned XGBoost model achieved:

```
R²    : 0.953
RMSE  : 673
MAE   : 460
RMSPE : 0.120
```

This model captures **over 95% of the variance in store sales**.

---

# Key Learnings

* Feature engineering significantly improves model accuracy.
* Gradient boosting models perform best on structured retail datasets.
* Removing multicollinearity improves model stability.
* Hyperparameter tuning can dramatically improve model performance.

---

# Technologies Used

Python
Pandas
NumPy
Scikit-learn
XGBoost
LightGBM
FastAPI
Streamlit

---

# Conclusion

This project demonstrates a complete production-ready machine learning pipeline capable of forecasting retail sales with high accuracy. The system integrates data engineering, model development, evaluation, and deployment into a unified workflow suitable for real-world business applications.
