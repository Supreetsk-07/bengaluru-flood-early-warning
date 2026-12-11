import os
import requests
import pandas as pd
import folium
from streamlit_folium import st_folium
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="Bengaluru Rainfall & Flood Early Warning System",
    page_icon="🌧️",
    layout="wide",
)

st.title("AI/ML Heavy Rainfall Early Warning & Urban Flood System — Bengaluru")
st.caption("0–3 Hour LSTM Rainfall Forecasting | XGBoost Inundation Depth | Random Forest Risk Classification | MySQL")

RISK_COLORS = {"Low": "green", "Medium": "orange", "High": "red"}


@st.cache_data(ttl=120)
def call_api(endpoint: str):
    resp = requests.get(f"{API_BASE_URL}{endpoint}", timeout=60)
    resp.raise_for_status()
    return resp.json()


if st.sidebar.button("Refresh Live Predictions"):
    st.cache_data.clear()

tab_map, tab_forecast, tab_alerts, tab_history = st.tabs([
    "Interactive Bengaluru Flood Map",
    "0–3 Hr Rainfall Forecast",
    "Location-Wise Early Warnings",
    "Historical Analysis & MySQL Logs",
])

try:
    pred_data = call_api("/api/v1/predict/all")["zones"]
    df_pred = pd.DataFrame(pred_data)
except Exception as exc:
    st.error(f"Could not connect to FastAPI backend at {API_BASE_URL}: {exc}")
    st.stop()

with tab_map:
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Monitored Zones", len(df_pred))
    col2.metric("High Risk Zones", int((df_pred["risk_level"] == "High").sum()))
    col3.metric("Medium Risk Zones", int((df_pred["risk_level"] == "Medium").sum()))
    col4.metric("Max Forecast Rain (3h)", f"{df_pred['forecast_3h_rain_mm'].max():.1f} mm")

    m = folium.Map(location=[12.9716, 77.5946], zoom_start=11, tiles="CartoDB positron")
    for _, row in df_pred.iterrows():
        color = RISK_COLORS.get(row["risk_level"], "blue")
        popup_html = (
            f"<b>{row['zone']}</b><br>"
            f"Risk: <b>{row['risk_level']}</b><br>"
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

    st_folium(m, width=1100, height=520)

with tab_forecast:
    st.subheader("Zone-Wise 0–3 Hour LSTM Rainfall Forecast (mm/hr)")
    fig_rain = px.bar(
        df_pred,
        x="zone",
        y=["rain_t1_mm", "rain_t2_mm", "rain_t3_mm"],
        barmode="group",
        labels={"value": "Rainfall (mm)", "variable": "Hour Horizon"},
    )
    st.plotly_chart(fig_rain, use_container_width=True)
    st.dataframe(
        df_pred[["zone", "rain_t1_mm", "rain_t2_mm", "rain_t3_mm", "forecast_3h_rain_mm"]],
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
    hist_df = pd.DataFrame(call_api(f"/api/v1/history/weather?days={hist_days}"))
    fig_hist = px.line(hist_df, x="time", y="rain", labels={"time": "Date", "rain": "Daily Rain (mm)"})
    st.plotly_chart(fig_hist, use_container_width=True)

    st.subheader("Recent Flood Predictions Stored in MySQL")
    db_preds = pd.DataFrame(call_api("/api/v1/history/predictions?limit=30"))
    st.dataframe(db_preds, use_container_width=True)
