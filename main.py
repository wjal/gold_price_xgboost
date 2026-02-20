from dotenv import load_dotenv 
load_dotenv()
import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error
import seaborn as sns
import matplotlib.pyplot as plt


# load dataset, parse dates, inspect cols & data types.
# confirm the date range (should be 2021/01/01 - 2026/01/30)
X_full = pd.read_csv("data/vishardmehta/gold-price-forecasting-dataset/versions/1/gold_price_forecasting_dataset.csv", parse_dates=["date"],index_col="date")
X_full.columns = X_full.columns.str.replace(" ", "_")
print(X_full.index.min(), X_full.index.max())
X_full.info()
print(X_full.describe())
total_missing = 0 + X_full.isna().sum()
print(f"Total missing values \n\r{total_missing}")
print(X_full.tail())

# Only numerical predictors were used to simplify the modeling pipeline.
# shouldnt be necessary, but keep in place for updated dataset (may have errors)
# drops any Nan's from close 
X_full.dropna(axis=0, subset=['close'], inplace=True)

# set horizon for business week (5 rows) from X values, to predict future returns - some X values may be calculated from that days close (high level of leakage)
# target log returns as the target to ensure scale invariance, additivity over time, more stable statistical behavior compared to raw prices or simple returns.
horizon = 5

# shift close by business week
# convert to log returns
y = np.log(X_full["close"].shift(-horizon)) - np.log(X_full["close"])
y.name = "log_return_fwd"
# remove target
X = X_full.drop(['close'], axis=1)


print(type(X))

# --- TRAIN AND PREDICT ---


# create 1 day, 1 week, 1 month lagging values
# helps capture momentum
lags = [1, 5, 20]
lag_cols = [
    "adj_close",
    "daily_return",
    "volatility_7",
    "volatility_30",
    "rsi",
    "macd",
    "macd_signal",
    "ma_7",
    "ma_30",
    "ma_90",
]

X_lagged = X.copy()
# add lagging indicator columns
for col in lag_cols:
    for l in lags:
        X_lagged[f"{col}_lag{l}"] = X[col].shift(l)

X_lagged["price_vs_ma30"] = X_lagged["adj_close"] / X_lagged["ma_30"] - 1

X_lagged["high_vol"] = (
    X_lagged["volatility_30"] > X_lagged["volatility_30"].rolling(60).median()
).astype(int)

X_lagged = X_lagged.shift(1)

data = pd.concat([X_lagged, y], axis=1).dropna()

X_final = data.drop(columns=["log_return_fwd"])
y_final = data["log_return_fwd"]

# split data in to training/testing ---- must use chronological time split here

X_train = X_final.loc[:'2024-12-31']
X_test  = X_final.loc['2025-01-01':]
y_train = y_final.loc[:'2024-12-31']
y_test  = y_final.loc['2025-01-01':]



mae_scores = []
# running three xgboost models with differing params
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


mae_scores = []
model_predictions = []

def run_models(params):
    model = XGBRegressor(**params)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    mae_scores.append(mean_absolute_error(y_test, y_pred))
    model_predictions.append(y_pred)

# xgboost models
for params in xgboost_params:
    run_models(params)

# baseline 
mae_zero = mean_absolute_error(y_test, np.zeros_like(y_test))
print(f"Zeros Like MAE: {mae_zero}")

for i, mae in enumerate(mae_scores):
    print(f"XGBoost model {i+1} MAE: {mae}")


# --- VISUALIZE ---


predicted_series = {}
for i, y_pred in enumerate(model_predictions):
    pred_dates = []
    for d in y_test.index:
        shifted = d + pd.Timedelta(days=horizon)
        # find the index of the next available trading day
        idx = X_full.index.searchsorted(shifted, side="left")
        next_date = X_full.index[idx]
        pred_dates.append(next_date)

    # predicted price = actual close on the test date * exp(log return)
    pred_close = X_full.loc[y_test.index, "close"].values * np.exp(y_pred)
    predicted_series[f"XGB Model {i+1}"] = pd.Series(pred_close, index=pred_dates)
    

sns.set_theme(style="whitegrid")
plt.figure(figsize=(14, 7))

# actual close values from dataset
all_pred_dates = sorted(set().union(*[s.index for s in predicted_series.values()]))
actual_close = X_full.loc[all_pred_dates, "close"]
sns.lineplot(x=actual_close.index, y=actual_close.values, label="Actual Close", color="black", linewidth=2.5)

# predicted
for name, series in predicted_series.items():
    sns.lineplot(x=series.index, y=series.values, label=name, alpha=0.8)

plt.title(f"Actual vs XGBoost Predictions ({horizon}-Day Horizon)")
plt.xlabel("Date")
plt.ylabel("Close Price")
plt.legend()
plt.tight_layout()
plt.show()
