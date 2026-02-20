# Gold Price Forecasting with XGBoost

## Overview

This project demonstrates a time series forecasting workflow for gold prices using **XGBoost regression models**. The goal is to predict **5-day ahead log returns** and convert these predictions into estimated future gold prices, then visualize them alongside the actual historical prices.

The workflow includes:

- Data loading and cleaning
- Feature engineering with lagged indicators
- Chronological train/test split
- XGBoost model training with multiple parameter sets
- Evaluation with Mean Absolute Error (MAE)
- Visualization of predicted vs actual gold prices

---

## Dataset

The dataset is expected at:

[data/vishardmehta/gold-price-forecasting-dataset/versions/1/gold_price_forecasting_dataset.csv](data/vishardmehta/gold-price-forecasting-dataset/versions/1/gold_price_forecasting_dataset.csv)


**Requirements:**

- CSV file with a `date` column
- Gold price columns such as:
  - `close`
  - `adj_close`
  - `daily_return`
  - `volatility_7`
  - `volatility_30`
  - `rsi`
  - `macd`
  - `macd_signal`
  - `ma_7`
  - `ma_30`
  - `ma_90`

The dataset should cover **2021-01-01 through 2026-01-30** for proper chronological train/test splits.

---

## Setup

### Python Environment

It is recommended to use a virtual environment:

- Contains daily gold price information from **2021-01-01 to 2026-01-30**.
- Columns include numerical indicators such as `adj_close`, `daily_return`, `volatility_7`, `volatility_30`, `rsi`, `macd`, `macd_signal`, moving averages (`ma_7`, `ma_30`, `ma_90`), and the target `close` price.
- Only numerical predictors are used to simplify the modeling pipeline.
- Missing values in the `close` column are dropped.

---

## Installation

Ensure Python 3.10+ is installed. Required packages:

pip install python-dotenv pandas numpy xgboost scikit-learn seaborn matplotlib

or

pip3 install python-dotenv pandas numpy xgboost scikit-learn seaborn matplotlib 

## Feature Engineering

- Target: 5-day forward log returns to stabilize variance and maintain additivity over time.
- Lagged features: 1-day, 1-week, 1-month lag values for selected indicators to capture momentum.
- price_vs_ma30 = deviation from 30-day moving average
- high_vol = volatility spikes above 60-day median
- Lagged features are shifted by 1 to prevent lookahead bias.


## Train/Test Split

Chronological split to avoid data leakage:

- Training: up to 2024-12-31
- Testing: from 2025-01-01 onwards

## XGBoost Models

Three XGBoost regression models are trained with different hyperparameters:

```
xgboost_params = [
    {},  # default params for a baseline XGBoost
    {
        "n_estimators": 100,
        "max_depth": 2,
        "learning_rate": 0.03
    },
    {
        "n_estimators": 100,
        "max_depth": 2,
        "learning_rate": 0.03,
        "subsample": 0.7,
        "colsample_bytree": 0.7,
        "reg_alpha": 1.0,
        "reg_lambda": 10.0,
        "objective": "reg:squarederror",
        "random_state": 42
    }
]
```

## Evaluation

Mean Absolute Error (MAE) is used to evaluate models:
```
mae_zero = mean_absolute_error(y_test, np.zeros_like(y_test))
print(f"Zeros Like MAE: {mae_zero}")

Print MAE for each model:

for i, mae in enumerate(mae_scores):
print(f"XGBoost model {i+1} MAE: {mae}")
```# gold_price_xgboost
