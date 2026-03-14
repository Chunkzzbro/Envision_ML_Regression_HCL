# Changelog

## v0.1
Initial project structure

## v0.2 — Sprint 1: Data Ingestion
- Added src/utils/logger.py — centralized logging
- Added src/utils/config.py — project path configuration
- Added src/ingestion/load_sales_data.py — train.csv loader
- Added src/ingestion/load_store_data.py — store.csv loader
- Added src/ingestion/merge_datasets.py — dataset merger (left join on Store)
- Added tests/test_ingestion.py — 12 unit tests (all passing)
- Generated data/interim/merged_data.csv (1,017,209 rows x 18 columns)

## v0.3 — Sprint 2: Data Preprocessing
- Added src/preprocessing/missing_value_handler.py — null imputation
- Added src/preprocessing/closed_store_filter.py — removes closed/zero-sales rows
- Added src/preprocessing/categorical_encoding.py — integer encoding for categoricals
- Added tests/test_preprocessing.py — 9 unit tests (all passing)

## v0.4 — Sprint 3: Exploratory Data Analysis
- Added src/eda/sales_distribution.py — histogram + boxplot + stats
- Added src/eda/seasonality_analysis.py — monthly/yearly trends + day-of-week
- Added src/eda/promotion_analysis.py — promo vs no-promo lift analysis
- Added tests/test_eda.py — 6 unit tests (all passing)

## v0.5 — Sprint 4: Feature Engineering
- Added src/features/date_features.py — Year, Month, Day, WeekOfYear, IsWeekend, IsMonthStart, IsMonthEnd
- Added src/features/promotion_features.py — Promo2Active, PromoCombo
- Added src/features/competition_features.py — CompetitionOpen (months), CompetitionDistanceLog
- Added tests/test_features.py — 8 unit tests (all passing)

## v0.6 — Sprint 5: Feature Selection
- Added src/feature_selection/correlation_analysis.py — heatmap, top correlations, high-corr drop
- Added src/feature_selection/vif_analysis.py — VIF calculation, high-VIF drop
- Added tests/test_feature_selection.py — 6 unit tests (all passing)

## v0.6 — Sprint 6: Model Training
- Added src/models/linear_regression.py — baseline (R2=0.21)
- Added src/models/random_forest.py — tree ensemble (R2=0.77)
- Added src/models/xgboost_model.py — gradient boosting (R2=0.91)
- Added src/models/lightgbm_model.py — leaf-wise boosting (R2=0.81)
- Added tests/test_models.py — 8 unit tests (all passing)
- Generated data/processed/model_comparison.csv

## v0.7 — Sprint 7: Hyperparameter Tuning
- Added src/tuning/hyperparameter_tuning.py — RandomizedSearchCV for XGBoost + LightGBM
- Added tests/test_tuning.py — 4 unit tests (all passing)
- XGBoost tuned: R2=0.953, RMSPE=0.120 (was R2=0.905, RMSPE=0.170)
- LightGBM tuned: R2=0.941, RMSPE=0.132 (was R2=0.808, RMSPE=0.245)
- Saved best_params.json and updated model_comparison.csv

## v0.8 — Sprint 8: Evaluation
- Added src/evaluation/rmse.py, mae.py, r2_score.py, residual_plots.py
- Added tests/test_evaluation.py — 8 unit tests (all passing)
- Residual plots: residuals vs predicted, histogram, actual vs predicted
- Ensemble evaluation (XGBoost + LightGBM average)

## v0.9 — Sprint 9: Deployment
- Added src/pipeline/training_pipeline.py — full pipeline, trains and saves model
- Added api/app.py — FastAPI with /predict and /health endpoints
- Added ui/dashboard.py — Streamlit prediction dashboard
- Added tests/test_api.py — 5 unit tests (all passing)
- Generated models/sales_forecast_model.pkl (tuned XGBoost)
