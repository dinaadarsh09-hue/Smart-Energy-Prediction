"""Create a reproducible synthetic daily energy dataset for demonstration."""
from pathlib import Path
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
dates = pd.date_range("2023-01-01", periods=1095, freq="D")
t = np.arange(len(dates))
annual = 18 * np.sin(2 * np.pi * t / 365.25)
weekly = np.where(dates.dayofweek >= 5, -12, 8)
trend = 0.025 * t
noise = rng.normal(0, 9, len(dates))
energy = 230 + annual + weekly + trend + noise
energy = np.maximum(energy, 80).round(2)
df = pd.DataFrame({"date": dates, "energy_kwh": energy})
out = Path(__file__).resolve().parent / "data" / "energy_consumption.csv"
out.parent.mkdir(exist_ok=True)
df.to_csv(out, index=False)
print(f"Saved {len(df)} rows to {out}")
