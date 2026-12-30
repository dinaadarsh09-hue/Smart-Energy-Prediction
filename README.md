# Smart Energy Consumption and Demand Prediction Platform

**Course project | Data Science | Time-Series Forecasting**

## 1. Project overview
This project explores daily electricity consumption and forecasts short-term energy demand from historical readings. It includes data preparation, time-based feature engineering, a machine-learning forecasting model, evaluation metrics, and an interactive Streamlit dashboard.

> **Dataset note:** `data/energy_consumption.csv` is a synthetic demonstration dataset generated with a reproducible random seed. It is not actual household or utility meter data. Replace it with real, appropriately licensed readings before making real-world claims.

## 2. Objectives
- Explore daily and monthly energy-consumption patterns.
- Examine weekday/weekend differences, trends and seasonal variation.
- Build a forecasting model using lag and rolling-average features.
- Evaluate predictions using MAE, RMSE and R² on a chronological holdout set.
- Display historical consumption and future demand estimates in a dashboard.

## 3. Technology
Python, Pandas, NumPy, Matplotlib, Scikit-learn, Streamlit.

## 4. Project structure
```text
Smart_Energy_Consumption_Demand_Prediction/
├── app.py
├── generate_data.py
├── requirements.txt
├── README.md
├── data/
│   └── energy_consumption.csv
├── src/
│   ├── __init__.py
│   └── pipeline.py
├── models/
└── reports/
```

## 5. Run locally (Windows)
1. Install Python 3.10 or later.
2. Open this folder in VS Code.
3. Open Terminal and create a virtual environment:
   ```powershell
   py -m venv .venv
   .\.venv\Scripts\activate
   ```
4. Install packages:
   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
5. Start the dashboard:
   ```powershell
   streamlit run app.py
   ```
6. The app should open in your browser at `http://localhost:8501`.

If you want to regenerate the demo data:
```powershell
python generate_data.py
```

## 6. Methodology
1. Sort observations by date and remove duplicate dates.
2. Create calendar features: weekday, month, day of year and weekend flag.
3. Create lag features (previous 1, 2, 7, 14 and 28 days) and 7-/28-day rolling means.
4. Split the data chronologically: first 80% for training, final 20% for testing.
5. Train a Random Forest Regressor.
6. Evaluate with:
   - **MAE:** average absolute prediction error, in kWh.
   - **RMSE:** square-root mean squared error, in kWh; penalizes larger errors.
   - **R²:** proportion of test-set variance explained by the model.
7. Forecast future days recursively, feeding each prediction into the next forecast step.

## 7. Use real data
Prepare a CSV with these columns:
```csv
date,energy_kwh
2025-01-01,245.6
2025-01-02,251.2
```
Use one row per day, chronological dates, and numeric energy values in kWh. Back up the original file, then replace `data/energy_consumption.csv` with your data. Aim for at least 90 daily observations; more history is preferable. Document the source, collection period, units, missing-value handling and permissions in your report.

## 8. Limitations and future improvements
- Synthetic data is only for demonstrating the workflow.
- Random Forest does not explicitly model all long-term time-series dynamics.
- Recursive forecasts can accumulate error over longer horizons.
- Future work: compare with seasonal-naive, ARIMA/SARIMA, XGBoost or LSTM; add weather and tariff variables; use real smart-meter data; and add prediction intervals.

## 9. Suggested report chapters
1. Introduction and problem statement
2. Literature review / related work
3. Dataset description and data preprocessing
4. Exploratory data analysis
5. Feature engineering and model development
6. Evaluation and results
7. Dashboard implementation
8. Conclusion, limitations and future scope

## 10. GitHub upload
See the step-by-step instructions provided with the project in the chat. Do not upload passwords, API keys or private customer data.
