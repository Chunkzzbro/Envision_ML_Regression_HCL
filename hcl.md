# HCL Hackathon ML Regression Pipeline

Objective  
Build an end-to-end ML system capable of predicting numerical values using historical data.

Dataset  
Rossmann Store Sales dataset.

Evaluation metrics  
RMSE  
MAE  
R²

---

Sprint 1
Data ingestion

Tasks
Load CSV datasets  
Merge sales + store metadata  

Deliverable
Merged dataset

---

Sprint 2
Data preprocessing

Tasks
Missing value imputation  
Remove invalid rows  
Categorical encoding  
Normalization

Deliverable
Clean training dataset

---

Sprint 3
Exploratory data analysis

Tasks
Sales distribution plots  
Seasonality analysis  
Promotion effect analysis  

Deliverable
EDA notebook

---

Sprint 4
Feature engineering

Tasks
Date feature extraction  
Promotion features  
Competition features  
Rolling statistics

Deliverable
Feature dataset

---

Sprint 5
Feature selection

Tasks
Correlation analysis  
VIF multicollinearity removal

---

Sprint 6
Model training

Models
Linear Regression  
Random Forest  
XGBoost  
LightGBM

---

Sprint 7
Hyperparameter tuning

Methods
GridSearchCV  
RandomSearch  
Optuna

---

Sprint 8
Evaluation

Metrics
RMSE  
MAE  
R²  
Residual plots

---

Sprint 9
Deployment

FastAPI prediction API  
Streamlit UI  
Model serialization (.pkl)