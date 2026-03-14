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
