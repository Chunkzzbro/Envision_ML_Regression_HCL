# Development Documentation

## Sprint 1 — Data Ingestion

### Commit ID
See git log

### Files Modified
- src/utils/logger.py — Centralized logging (pipeline.log + debug.log)
- src/utils/config.py — Project paths and constants
- src/ingestion/load_sales_data.py — Loads train.csv into DataFrame
- src/ingestion/load_store_data.py — Loads store.csv into DataFrame
- src/ingestion/merge_datasets.py — Merges sales + store on Store column
- tests/test_ingestion.py — 12 unit tests for ingestion module

### Changes Implemented
- Created logging utility with dual file handlers (pipeline.log for INFO+, debug.log for ERROR+)
- Created config module with all project paths
- Implemented CSV loading for train.csv (1,017,209 rows, 9 columns)
- Implemented CSV loading for store.csv (1,115 rows, 10 columns)
- Merged datasets using left join on Store column producing 1,017,209 rows x 18 columns
- Saved merged output to data/interim/merged_data.csv
- All 12 unit tests passing

### Dataset Summary

**train.csv** — 1,017,209 rows, 9 columns
Columns: Store, DayOfWeek, Date, Sales, Customers, Open, Promo, StateHoliday, SchoolHoliday

**store.csv** — 1,115 rows, 10 columns
Columns: Store, StoreType, Assortment, CompetitionDistance, CompetitionOpenSinceMonth, CompetitionOpenSinceYear, Promo2, Promo2SinceWeek, Promo2SinceYear, PromoInterval

**merged_data.csv** — 1,017,209 rows, 18 columns (left join on Store)

### Example

Input
```json
{
  "Store": 1,
  "Promo": 1,
  "DayOfWeek": 5
}
```

Prediction
Sales = 5400

## Sprint 2 — Data Preprocessing

### Files Modified
- src/preprocessing/missing_value_handler.py — Fills nulls in competition/promo columns
- src/preprocessing/closed_store_filter.py — Removes closed stores and zero-sales rows
- src/preprocessing/categorical_encoding.py — Maps StateHoliday, StoreType, Assortment to integers
- tests/test_preprocessing.py — 9 unit tests for preprocessing module

### Changes Implemented
- CompetitionDistance nulls filled with median; CompetitionOpenSince* and Promo2Since* filled with 0; PromoInterval filled with empty string
- Filtered rows where Open != 1 or Sales == 0
- Encoded StateHoliday (0/a/b/c -> 0/1/2/3), StoreType (a-d -> 1-4), Assortment (a-c -> 1-3)
- All 9 unit tests passing

## Sprint 3 — Exploratory Data Analysis

### Files Modified
- src/eda/sales_distribution.py — Sales histogram, boxplot by day, descriptive stats
- src/eda/seasonality_analysis.py — Monthly/yearly trends, day-of-week averages
- src/eda/promotion_analysis.py — Promo vs no-promo comparison, lift calculation
- tests/test_eda.py — 6 unit tests for EDA module

### Changes Implemented
- Sales distribution plots with skew analysis
- Seasonality: identifies peak/low months and day-of-week patterns
- Promotion analysis: calculates percentage lift from promotions
- All 6 unit tests passing

## Sprint 4 — Feature Engineering

### Files Modified
- src/features/date_features.py — 7 date-derived features
- src/features/promotion_features.py — Promo2Active flag, PromoCombo score
- src/features/competition_features.py — CompetitionOpen months, log-transformed distance
- tests/test_features.py — 8 unit tests

### Changes Implemented
- Date: Year, Month, Day, WeekOfYear, IsWeekend, IsMonthStart, IsMonthEnd
- Promotion: Promo2Active (checks if current month is in PromoInterval), PromoCombo (Promo + Promo2Active)
- Competition: CompetitionOpen (months since competitor opened), CompetitionDistanceLog (log1p transform)
- All 8 unit tests passing

## Sprint 5 — Feature Selection

### Files Modified
- src/feature_selection/correlation_analysis.py — correlation matrix, heatmap, drop threshold
- src/feature_selection/vif_analysis.py — VIF computation, multicollinearity removal
- tests/test_feature_selection.py — 6 unit tests

### Changes Implemented
- Correlation heatmap with top-N feature ranking against Sales
- Auto-drop features with inter-correlation > 0.95
- VIF calculation via OLS regression, auto-drop features with VIF > 10
- All 6 unit tests passing

## Sprint 6 — Model Training

### Files Modified
- src/models/linear_regression.py, random_forest.py, xgboost_model.py, lightgbm_model.py
- tests/test_models.py — 8 unit tests
- data/processed/model_comparison.csv

### Results (844,338 rows, 26 features, 80/20 split)
| Model             | RMSE    | MAE     | R2     | RMSPE  |
|-------------------|---------|---------|--------|--------|
| Linear Regression | 2761.6  | 2012.7  | 0.2097 | 0.5041 |
| Random Forest     | 1481.9  | 1037.8  | 0.7724 | 0.2565 |
| XGBoost           |  957.6  |  673.5  | 0.9050 | 0.1699 |
| LightGBM          | 1361.1  |  980.7  | 0.8080 | 0.2450 |

Best performer: XGBoost (R2=0.91, RMSPE=0.17)

## Sprint 7 — Hyperparameter Tuning

### Files Modified
- src/tuning/hyperparameter_tuning.py — RandomizedSearchCV (25 iter, 3-fold CV)
- tests/test_tuning.py — 4 unit tests
- data/processed/model_comparison.csv — updated with tuned results
- data/processed/best_params.json — best hyperparameters

### Results
| Model | RMSE | MAE | R2 | RMSPE |
|-------|------|-----|----|----|
| XGBoost (tuned) | 673.3 | 460.5 | 0.9530 | 0.1200 |
| LightGBM (tuned) | 752.1 | 520.2 | 0.9414 | 0.1321 |

### Best Hyperparameters
XGBoost: n_estimators=500, max_depth=10, lr=0.1, subsample=0.8, colsample=0.9, min_child_weight=5
LightGBM: n_estimators=500, max_depth=8, lr=0.15, num_leaves=127, subsample=0.7, colsample=0.9, min_child_samples=30

## Sprint 8 — Evaluation

### Files Modified
- src/evaluation/rmse.py — custom RMSE computation
- src/evaluation/mae.py — custom MAE computation
- src/evaluation/r2_score.py — custom R2 computation
- src/evaluation/residual_plots.py — 3-panel residual visualization
- tests/test_evaluation.py — 8 unit tests

### Changes Implemented
- Custom metric modules verified against known values
- Residual plots: scatter (residuals vs predicted), histogram, actual vs predicted
- Ensemble evaluation: XGBoost + LightGBM averaged predictions
- All 8 unit tests passing
- Production model selected: XGBoost (tuned) — R2=0.953, RMSPE=0.120

## Sprint 9 — Deployment

### Files Modified
- src/pipeline/training_pipeline.py — end-to-end pipeline
- api/app.py — FastAPI prediction API
- ui/dashboard.py — Streamlit UI
- models/sales_forecast_model.pkl — serialized tuned XGBoost
- tests/test_api.py — 5 unit tests

### Usage
1. Train model: `python src/pipeline/training_pipeline.py`
2. Start API: `uvicorn api.app:app --reload`
3. Start UI: `streamlit run ui/dashboard.py`
4. Test: `POST /predict` with store features, returns `{"prediction": numeric_value}`
