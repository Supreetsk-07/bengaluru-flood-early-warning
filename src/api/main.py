from fastapi import FastAPI, HTTPException
from src.data.weather_api import fetch_all_zones_current_snapshot, fetch_historical_weather
from src.data.preprocessing import build_zone_geospatial_features
from src.models.lstm_rainfall import predict_next_3h_rainfall
from src.models.flood_predictor import predict_zone_flood
from src.alerts.early_warning import generate_early_warning
from src.database.db_manager import (
    init_db,
    save_flood_predictions,
    save_rainfall_forecasts,
    fetch_recent_predictions,
    fetch_recent_warnings,
)

app = FastAPI(
    title="Bengaluru Heavy Rainfall & Urban Flood Early Warning API",
    version="1.0.0",
)


@app.on_event("startup")
def on_startup():
    init_db()


@app.get("/health")
def health():
    return {"status": "ok", "city": "Bengaluru", "database": "MySQL"}


@app.get("/api/v1/weather/live")
def get_live_weather():
    try:
        df = fetch_all_zones_current_snapshot()
        return df.to_dict(orient="records")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/v1/predict/all")
def run_citywide_prediction():
    try:
        zones_df = build_zone_geospatial_features()
        rain_forecasts = []
        flood_results = []

        for _, row in zones_df.iterrows():
            rf = predict_next_3h_rainfall(row["lat"], row["lon"])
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
        return {"zones": flood_results}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/v1/history/weather")
def get_historical_weather(days: int = 30):
    try:
        df = fetch_historical_weather(days_back=days)
        daily = (
            df.set_index("time")["rain"]
            .resample("D")
            .sum()
            .reset_index()
        )
        daily["time"] = daily["time"].dt.strftime("%Y-%m-%d")
        return daily.to_dict(orient="records")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/v1/history/predictions")
def get_saved_predictions(limit: int = 100):
    df = fetch_recent_predictions(limit=limit)
    return df.to_dict(orient="records")


@app.get("/api/v1/warnings")
def get_saved_warnings(limit: int = 50):
    df = fetch_recent_warnings(limit=limit)
    return df.to_dict(orient="records")
