import joblib
import numpy as np
import pandas as pd
import folium
from streamlit_folium import st_folium
import plotly.express as px
import streamlit as st
from tensorflow.keras.models import load_model

from src.config import LSTM_LOOKBACK_HOURS
from src.data.weather_api import fetch_live_hourly_weather, fetch_historical_weather
from src.data.preprocessing import FEATURE_COLS, clean_weather_dataframe, build_zone_geospatial_features
from src.models.lstm_rainfall import LSTM_MODEL_PATH, SCALER_PATH
from src.models.flood_predictor import predict_zone_flood
from src.alerts.early_warning import generate_early_warning
from src.database.db_manager import (
    init_db,
    save_flood_predictions,
    save_rainfall_forecasts,
    fetch_recent_predictions,
)

st.set_page_config(
    page_title="Bengaluru Rainfall & Flood Early Warning System",
    page_icon="🌧️",
    layout="wide",
)

st.title("AI/ML Heavy Rainfall Early Warning & Urban Flood System — Bengaluru")
st.caption("0–3 Hr LSTM Rainfall | XGBoost Inundation | Random Forest Risk | MySQL")

RISK_COLORS = {"Low": "green", "Medium": "orange", "High": "red"}


@st.cache_resource
def load_ml_assets():
    init_db()
    lstm_model = load_model(LSTM_MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return lstm_model, scaler


def predict_zone_3h_fast(lstm_model, scaler, lat: float, lon: float, fallback_df=None) -> dict:
    try:
        df = fetch_live_hourly_weather(lat=lat, lon=lon, past_days=2, forecast_days=1)
    except Exception:
        if fallback_df is None:
            raise
        df = fallback_df

    cleaned = clean_weather_dataframe(df)
    latest = cleaned.iloc[-1]
    recent_24 = cleaned[FEATURE_COLS].tail(LSTM_LOOKBACK_HOURS).values.astype(np.float32)

    scaled_seq = scaler.transform(recent_24)
    X_input = np.expand_dims(scaled_seq, axis=0)
    pred_scaled = lstm_model.predict(X_input, verbose=0)[0]

    rain_min = scaler.data_min_[0]
    rain_max = scaler.data_max_[0]
    scale_range = max(rain_max - rain_min, 1e-6)
    pred_mm = np.clip(pred_scaled * scale_range + rain_min, 0.0, None)

    return {
        "temp_c": round(float(latest["temperature_2m"]), 1),
        "humidity_pct": round(float(latest["relative_humidity_2m"]), 0),
        "wind_kmh": round(float(latest["wind_speed_10m"]), 1),
        "pressure_hpa": round(float(latest["surface_pressure"]), 1),
        "rain_t1_mm": round(float(pred_mm[0]), 2),
        "rain_t2_mm": round(float(pred_mm[1]), 2),
        "rain_t3_mm": round(float(pred_mm[2]), 2),
        "total_3h_mm": round(float(np.sum(pred_mm)), 2),
    }


@st.cache_data(ttl=180, show_spinner=False)
def run_all_predictions(sim_mode: str, custom_rain_mm: float) -> pd.DataFrame:
    lstm_model, scaler = load_ml_assets()
    zones_df = build_zone_geospatial_features()
    city_fallback_df = fetch_live_hourly_weather(past_days=2, forecast_days=1)

    rain_forecasts = []
    flood_results = []

    for idx, row in zones_df.iterrows():
        rf = predict_zone_3h_fast(
            lstm_model, scaler, row["lat"], row["lon"], fallback_df=city_fallback_df
        )

        # Apply optional storm simulation for project demo/testing on dry days
        if sim_mode == "Moderate Monsoon (45 mm / 3h)":
            factor = 0.85 + (idx % 4) * 0.1
            rf["rain_t1_mm"] = round(12.0 * factor, 2)
            rf["rain_t2_mm"] = round(18.0 * factor, 2)
            rf["rain_t3_mm"] = round(15.0 * factor, 2)
            rf["total_3h_mm"] = round(rf["rain_t1_mm"] + rf["rain_t2_mm"] + rf["rain_t3_mm"], 2)
        elif sim_mode == "Heavy Cloudburst (95 mm / 3h)":
            factor = 0.85 + (idx % 4) * 0.12
            rf["rain_t1_mm"] = round(28.0 * factor, 2)
            rf["rain_t2_mm"] = round(38.0 * factor, 2)
            rf["rain_t3_mm"] = round(29.0 * factor, 2)
            rf["total_3h_mm"] = round(rf["rain_t1_mm"] + rf["rain_t2_mm"] + rf["rain_t3_mm"], 2)
        elif sim_mode == "Custom Rainfall Slider":
            rf["rain_t1_mm"] = round(custom_rain_mm * 0.30, 2)
            rf["rain_t2_mm"] = round(custom_rain_mm * 0.40, 2)
            rf["rain_t3_mm"] = round(custom_rain_mm * 0.30, 2)
            rf["total_3h_mm"] = round(custom_rain_mm, 2)

        rf["zone"] = row["zone"]
        rain_forecasts.append(rf)

        fp = predict_zone_flood(
            rain_3h_mm=rf["total_3h_mm"],
            elevation_m=row["elevation_m"],
            drainage_dist_m=row["drainage_dist_m"],
            impervious_pct=row["impervious_pct"],
        )
        msg = generate_early_warning(
            zone=row["zone"],
            rain_3h_mm=rf["total_3h_mm"],
            depth_cm=fp["predicted_depth_cm"],
            risk_level=fp["risk_level"],
        )
        flood_results.append({
            "zone": row["zone"],
            "lat": row["lat"],
            "lon": row["lon"],
            "temp_c": rf["temp_c"],
            "humidity_pct": rf["humidity_pct"],
            "wind_kmh": rf["wind_kmh"],
            "pressure_hpa": rf["pressure_hpa"],
            "rain_t1_mm": rf["rain_t1_mm"],
            "rain_t2_mm": rf["rain_t2_mm"],
            "rain_t3_mm": rf["rain_t3_mm"],
            "forecast_3h_rain_mm": rf["total_3h_mm"],
            "predicted_depth_cm": fp["predicted_depth_cm"],
            "predicted_extent_sqkm": fp["predicted_extent_sqkm"],
            "risk_level": fp["risk_level"],
            "alert_message": msg,
        })

    save_rainfall_forecasts(rain_forecasts)
    save_flood_predictions(flood_results)
    return pd.DataFrame(flood_results)


@st.cache_data(ttl=600, show_spinner=False)
def get_cached_history(days: int) -> pd.DataFrame:
    hist_df = fetch_historical_weather(days_back=days)
    return hist_df.set_index("time")["rain"].resample("D").sum().reset_index()


st.sidebar.header("Scenario & Controls")
sim_mode = st.sidebar.selectbox(
    "Weather Input Mode",
    [
        "Live Weather (Open-Meteo)",
        "Moderate Monsoon (45 mm / 3h)",
        "Heavy Cloudburst (95 mm / 3h)",
        "Custom Rainfall Slider",
    ],
)
custom_rain_mm = 0.0
if sim_mode == "Custom Rainfall Slider":
    custom_rain_mm = st.sidebar.slider("Simulated 3h Rainfall (mm)", 0.0, 150.0, 60.0, 5.0)

if st.sidebar.button("Refresh Predictions"):
    st.cache_data.clear()

status_box = st.info("Loading Bengaluru weather and AI/ML predictions...")
try:
    df_pred = run_all_predictions(sim_mode, custom_rain_mm)
    status_box.empty()
except Exception as exc:
    status_box.empty()
    st.error(f"Error while running predictions: {exc}")
    st.exception(exc)
    st.stop()

if sim_mode == "Live Weather (Open-Meteo)" and df_pred["forecast_3h_rain_mm"].max() == 0:
    st.info(
        "Live Bengaluru weather currently shows 0.0 mm rainfall (dry conditions). "
        "Switch 'Weather Input Mode' in the left sidebar to 'Moderate Monsoon' or 'Heavy Cloudburst' "
        "to test and demonstrate flood inundation & High/Medium alerts."
    )

tab_map, tab_forecast, tab_alerts, tab_history = st.tabs([
    "Interactive Bengaluru Flood Map",
    "0–3 Hr Rainfall Forecast",
    "Location-Wise Early Warnings",
    "Historical Analysis & MySQL Logs",
])

with tab_map:
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Monitored Zones", len(df_pred))
    col2.metric("High Risk Zones", int((df_pred["risk_level"] == "High").sum()))
    col3.metric("Medium Risk Zones", int((df_pred["risk_level"] == "Medium").sum()))
    col4.metric("Max Forecast Rain (3h)", f"{df_pred['forecast_3h_rain_mm'].max():.1f} mm")

    m = folium.Map(location=[12.9716, 77.5946], zoom_start=11, tiles="OpenStreetMap")
    for _, row in df_pred.iterrows():
        color = RISK_COLORS.get(row["risk_level"], "blue")
        popup_html = (
            f"<b>{row['zone']}</b><br>"
            f"Risk: <b>{row['risk_level']}</b><br>"
            f"Temp: {row['temp_c']} °C | Humidity: {row['humidity_pct']}%<br>"
            f"3h Rain Forecast: {row['forecast_3h_rain_mm']} mm<br>"
            f"Est. Depth: {row['predicted_depth_cm']} cm<br>"
            f"Est. Extent: {row['predicted_extent_sqkm']} sq.km"
        )
        folium.Circle(
            location=[row["lat"], row["lon"]],
            radius=max(400, float(row["predicted_extent_sqkm"]) * 900),
            color=color,
            fill=True,
            fill_opacity=0.35,
            popup=folium.Popup(popup_html, max_width=260),
        ).add_to(m)
        folium.Marker(
            location=[row["lat"], row["lon"]],
            tooltip=f"{row['zone']} ({row['risk_level']})",
            icon=folium.Icon(color=color, icon="tint", prefix="fa"),
        ).add_to(m)

    m.fit_bounds([[df_pred["lat"].min(), df_pred["lon"].min()], [df_pred["lat"].max(), df_pred["lon"].max()]])
    st_folium(m, width=1100, height=540, returned_objects=[])

with tab_forecast:
    st.subheader("Zone-Wise Live Weather & 0–3 Hour Rainfall Forecast")
    fig_rain = px.bar(
        df_pred,
        x="zone",
        y=["rain_t1_mm", "rain_t2_mm", "rain_t3_mm"],
        barmode="group",
        labels={"value": "Rainfall (mm)", "variable": "Hour Horizon"},
    )
    st.plotly_chart(fig_rain, use_container_width=True)
    st.dataframe(
        df_pred[[
            "zone",
            "temp_c",
            "humidity_pct",
            "wind_kmh",
            "pressure_hpa",
            "rain_t1_mm",
            "rain_t2_mm",
            "rain_t3_mm",
            "forecast_3h_rain_mm",
        ]],
        use_container_width=True,
    )

with tab_alerts:
    st.subheader("Active Location-Wise Early Warnings")
    risk_filter = st.multiselect("Filter by Risk Level", ["High", "Medium", "Low"], default=["High", "Medium", "Low"])
    filtered = df_pred[df_pred["risk_level"].isin(risk_filter)]
    for _, row in filtered.iterrows():
        if row["risk_level"] == "High":
            st.error(row["alert_message"])
        elif row["risk_level"] == "Medium":
            st.warning(row["alert_message"])
        else:
            st.success(row["alert_message"])

with tab_history:
    st.subheader("Historical Daily Rainfall (Open-Meteo Archive)")
    hist_days = st.slider("Days of history", min_value=14, max_value=90, value=30)
    try:
        daily = get_cached_history(hist_days)
        fig_hist = px.line(daily, x="time", y="rain", labels={"time": "Date", "rain": "Daily Rain (mm)"})
        st.plotly_chart(fig_hist, use_container_width=True)
    except Exception as exc:
        st.warning(f"Could not load historical chart: {exc}")

    st.subheader("Recent Flood Predictions Stored in MySQL")
    try:
        st.dataframe(fetch_recent_predictions(limit=30), use_container_width=True)
    except Exception as exc:
        st.warning(f"Could not load MySQL logs: {exc}")