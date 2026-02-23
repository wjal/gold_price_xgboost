
# Gold Price Forecasting
---
**Description:**
This project forecasts the next 3 months of gold prices using historical daily prices. The model uses lagged prices as features and a multi-step Linear Regression to generate the forecast.

**How to Run:**

1. Install dependencies:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn python-dotenv
```

2. Place the CSV dataset in `data/` folder.
3. Run the Python script:

```bash
python main.py
```

**Output:**

* Prints Train and Test MAE.
* Plots historical gold prices with a 3-month forecast beyond the last date.

**Data Source:**

* Kaggle: Gold, Silver Prices & Geopolitical Risk Dataset

**Dependencies:**
Python, Pandas, NumPy, scikit-learn, Matplotlib, Seaborn, python-dotenv

---
