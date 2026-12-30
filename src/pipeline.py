from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "energy_consumption.csv"

def load_data(path=DATA_PATH):
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    if not {"date", "energy_kwh"}.issubset(df.columns):
        raise ValueError("CSV must contain date and energy_kwh columns.")
    df["energy_kwh"] = pd.to_numeric(df["energy_kwh"], errors="coerce")
    df = df.dropna(subset=["energy_kwh"])
    return df

def prepare_features(df):
    x = df.copy().sort_values("date").reset_index(drop=True)
    x["dayofweek"] = x.date.dt.dayofweek
    x["month"] = x.date.dt.month
    x["dayofyear"] = x.date.dt.dayofyear
    x["is_weekend"] = (x.dayofweek >= 5).astype(int)
    for lag in [1, 2, 7, 14, 28]:
        x[f"lag_{lag}"] = x.energy_kwh.shift(lag)
    x["rolling_mean_7"] = x.energy_kwh.shift(1).rolling(7).mean()
    x["rolling_mean_28"] = x.energy_kwh.shift(1).rolling(28).mean()
    return x.dropna().reset_index(drop=True)

FEATURES = ["dayofweek", "month", "dayofyear", "is_weekend",
            "lag_1", "lag_2", "lag_7", "lag_14", "lag_28",
            "rolling_mean_7", "rolling_mean_28"]

def train_model(df):
    featured = prepare_features(df)
    if len(featured) < 60:
        raise ValueError("At least 90 daily observations are recommended.")
    split = int(len(featured) * 0.8)
    train, test = featured.iloc[:split], featured.iloc[split:]
    model = RandomForestRegressor(n_estimators=250, max_depth=10,
                                  min_samples_leaf=2, random_state=42, n_jobs=-1)
    model.fit(train[FEATURES], train["energy_kwh"])
    pred = model.predict(test[FEATURES])
    metrics = {
        "MAE": mean_absolute_error(test.energy_kwh, pred),
        "RMSE": np.sqrt(mean_squared_error(test.energy_kwh, pred)),
        "R2": r2_score(test.energy_kwh, pred)
    }
    return model, metrics, (test.date, test.energy_kwh, pred)

def forecast_next_days(df, model, horizon=7):
    history = df.sort_values("date").energy_kwh.astype(float).tolist()
    next_date = df.date.max() + pd.Timedelta(days=1)
    rows = []
    for i in range(horizon):
        date = next_date + pd.Timedelta(days=i)
        vals = {
            "dayofweek": date.dayofweek, "month": date.month,
            "dayofyear": date.dayofyear, "is_weekend": int(date.dayofweek >= 5),
            "lag_1": history[-1], "lag_2": history[-2], "lag_7": history[-7],
            "lag_14": history[-14], "lag_28": history[-28],
            "rolling_mean_7": float(np.mean(history[-7:])),
            "rolling_mean_28": float(np.mean(history[-28:]))
        }
        pred = max(0.0, float(model.predict(pd.DataFrame([vals])[FEATURES])[0]))
        rows.append({"date": date, "predicted_energy_kwh": round(pred, 2)})
        history.append(pred)
    return pd.DataFrame(rows)
