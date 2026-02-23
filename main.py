from dotenv import load_dotenv
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from pandas.tseries.offsets import BDay
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import seaborn as sns

load_dotenv()

# --- load data ---
X = pd.read_csv(
    "data/shreyanshdangi/gold-silver-price-vs-geopolitical-risk-19852025/versions/1/Gold-Silver-GeopoliticalRisk_HistoricalData.csv",
    parse_dates=["DATE"], index_col="DATE"
)

# --- get info --- 
X = X.sort_index()
X.columns = X.columns.str.replace(" ", "_")
print(X.index.min(), X.index.max())
X.info()
print(X.describe())
print(X.tail())


#  forecast settings 
horizon = 60  # 60 business days (~3 months)
n_lags = 20   # number of lag features

#  step and lag helper functions 
def make_lags(ts, lags, lead_time=1):
    return pd.concat(
        {f'lag_{i}': ts.shift(i) for i in range(lead_time, lags + lead_time)},
        axis=1
    )

def make_multistep_target(ts, steps):
    return pd.concat(
        {f'step_{i+1}': ts.shift(-i) for i in range(steps)},
        axis=1
    )

#  prepare features and multi-step target 
y_multi = make_multistep_target(X['GOLD_PRICE'], steps=horizon).dropna()
X_lags = make_lags(X['GOLD_PRICE'], lags=n_lags).fillna(0.0)
X_lags, y_multi = X_lags.align(y_multi, join='inner', axis=0)

#  TRAIN/TEST 
split_idx = int(len(X_lags) * 0.8)
X_train, X_test = X_lags.iloc[:split_idx], X_lags.iloc[split_idx:]
y_train, y_test = y_multi.iloc[:split_idx], y_multi.iloc[split_idx:]

#  fit 
model = LinearRegression()
model.fit(X_train, y_train)

#  predictions 
y_fit = pd.DataFrame(model.predict(X_train), index=X_train.index, columns=y_multi.columns)
y_pred = pd.DataFrame(model.predict(X_test), index=X_test.index, columns=y_multi.columns)

#  MAE 
print(f"Train MAE: {mean_absolute_error(y_train, y_fit):.2f}")
print(f"Test MAE: {mean_absolute_error(y_test, y_pred):.2f}")


# train on all historical lags
chain_model = LinearRegression()
chain_model.fit(X_lags, y_multi)

# recurs multi-step forecast
last_lags = X_lags.iloc[[-1]].copy()
horizon = y_multi.shape[1]

# predictions for each step in a dataframe
forecast_matrix = np.zeros((horizon, horizon))  

current_lags = last_lags.copy()

for step in range(horizon):
    pred = chain_model.predict(current_lags)[0]
    forecast_matrix[step, :] = pred
    # shift lags and append first step (next day)
    new_lags = np.roll(current_lags.values[0], -1)
    new_lags[-1] = pred[0]
    current_lags.iloc[0] = new_lags

# onvert to df with proper dates
future_dates = [X.index[-1] + BDay(i + 1) for i in range(horizon)]
forecast_df = pd.DataFrame(forecast_matrix, columns=[f'Step_{i+1}' for i in range(horizon)])
forecast_df.index = future_dates

sns.set_theme(style="whitegrid")
plt.figure(figsize=(14,6))

# actual historical prices
plt.plot(X['GOLD_PRICE'], color='black', linewidth=1.5, label="Actual Price")

# 3-motnh forecast beyond last day
future_dates = forecast_df.index
plt.plot(future_dates, forecast_df.iloc[:,0], color='red', linestyle='--', linewidth=2, label="3-Month Forecast")

# line at forecast start
plt.axvline(X.index[-1], color='gray', linestyle=':', label="Forecast Start")

plt.title("GOLD_PRICE: Historical and 3-Month Forecast")
plt.xlabel("Date")
plt.ylabel("Price (USD)")
plt.legend()
plt.tight_layout()
plt.show()