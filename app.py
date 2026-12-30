import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from src.pipeline import load_data, prepare_features, train_model, forecast_next_days, DATA_PATH

st.set_page_config(page_title="Smart Energy Forecast", page_icon="⚡", layout="wide")
st.title("⚡ Smart Energy Consumption & Demand Prediction")
st.caption("Time-series analysis and short-term electricity demand forecasting")

@st.cache_data
def get_data():
    return load_data(DATA_PATH)

df = get_data()
st.sidebar.header("Forecast settings")
horizon = st.sidebar.slider("Forecast horizon (days)", 1, 14, 7)

st.subheader("Historical consumption")
col1, col2, col3 = st.columns(3)
col1.metric("Total energy", f"{df['energy_kwh'].sum():,.0f} kWh")
col2.metric("Average daily use", f"{df['energy_kwh'].mean():,.1f} kWh")
col3.metric("Peak daily use", f"{df['energy_kwh'].max():,.1f} kWh")

fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(df["date"], df["energy_kwh"], linewidth=1.2)
ax.set_xlabel("Date"); ax.set_ylabel("Energy (kWh)"); ax.set_title("Daily energy consumption")
ax.grid(alpha=.25)
st.pyplot(fig)

left, right = st.columns(2)
with left:
    st.subheader("Monthly average consumption")
    monthly = df.assign(month=df.date.dt.to_period("M").astype(str)).groupby("month").energy_kwh.mean()
    fig2, ax2 = plt.subplots(figsize=(7, 3.5))
    monthly.plot(kind="bar", ax=ax2)
    ax2.set_ylabel("Average kWh"); ax2.tick_params(axis="x", rotation=45)
    st.pyplot(fig2)
with right:
    st.subheader("Weekday pattern")
    weekday = df.assign(day=df.date.dt.day_name()).groupby("day").energy_kwh.mean()
    weekday = weekday.reindex(["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"])
    fig3, ax3 = plt.subplots(figsize=(7, 3.5))
    weekday.plot(kind="bar", ax=ax3)
    ax3.set_ylabel("Average kWh"); ax3.tick_params(axis="x", rotation=35)
    st.pyplot(fig3)

st.subheader("Model evaluation")
model, metrics, _ = train_model(df)
m1, m2, m3 = st.columns(3)
m1.metric("MAE", f"{metrics['MAE']:.2f} kWh")
m2.metric("RMSE", f"{metrics['RMSE']:.2f} kWh")
m3.metric("R²", f"{metrics['R2']:.3f}")
st.caption("Metrics are calculated on the final 20% of dates, which are held out from training.")

st.subheader(f"Next {horizon} days: demand forecast")
forecast = forecast_next_days(df, model, horizon)
st.dataframe(forecast, use_container_width=True)
fig4, ax4 = plt.subplots(figsize=(11, 4))
recent = df.tail(45)
ax4.plot(recent.date, recent.energy_kwh, label="Historical")
ax4.plot(forecast.date, forecast.predicted_energy_kwh, marker="o", label="Forecast")
ax4.set_ylabel("Energy (kWh)"); ax4.legend(); ax4.grid(alpha=.25)
st.pyplot(fig4)

st.info("This course project uses a clearly labelled synthetic demonstration dataset. Replace it with your own meter readings before presenting real-world findings.")
with st.expander("View source data"):
    st.dataframe(df.tail(30), use_container_width=True)
