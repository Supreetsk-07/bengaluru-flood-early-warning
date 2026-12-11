from datetime import date, timedelta
from pathlib import Path
import requests
import pandas as pd
from src.config import BENGALURU_CENTER, BENGALURU_ZONES, DATA_RAW_DIR

OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"


def fetch_live_hourly_weather(
    lat: float = BENGALURU_CENTER[0],
    lon: float = BENGALURU_CENTER[1],
    past_days: int = 2,
    forecast_days: int = 1,
) -> pd.DataFrame:
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": ",".join([
            "temperature_2m",
            "relative_humidity_2m",
            "precipitation",
            "rain",
            "surface_pressure",
            "wind_speed_10m",
        ]),
        "past_days": past_days,
        "forecast_days": forecast_days,
        "timezone": "Asia/Kolkata",
    }
    resp = requests.get(OPEN_METEO_FORECAST_URL, params=params, timeout=20)
    resp.raise_for_status()
    hourly = resp.json()["hourly"]
    df = pd.DataFrame(hourly)
    df["time"] = pd.to_datetime(df["time"])
    return df


def fetch_historical_weather(
    lat: float = BENGALURU_CENTER[0],
    lon: float = BENGALURU_CENTER[1],
    days_back: int = 120,
) -> pd.DataFrame:
    end_dt = date.today() - timedelta(days=5)
    start_dt = end_dt - timedelta(days=days_back)
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_dt.isoformat(),
        "end_date": end_dt.isoformat(),
        "hourly": ",".join([
            "temperature_2m",
            "relative_humidity_2m",
            "precipitation",
            "rain",
            "surface_pressure",
            "wind_speed_10m",
        ]),
        "timezone": "Asia/Kolkata",
    }
    resp = requests.get(OPEN_METEO_ARCHIVE_URL, params=params, timeout=30)
    resp.raise_for_status()
    hourly = resp.json()["hourly"]
    df = pd.DataFrame(hourly)
    df["time"] = pd.to_datetime(df["time"])
    return df


def fetch_all_zones_current_snapshot() -> pd.DataFrame:
    rows = []
    for z in BENGALURU_ZONES:
        df = fetch_live_hourly_weather(z["lat"], z["lon"], past_days=1, forecast_days=1)
        latest = df.dropna().iloc[-1]
        rows.append({
            "zone": z["zone"],
            "lat": z["lat"],
            "lon": z["lon"],
            "time": latest["time"],
            "rain_mm": float(latest["rain"]),
            "precipitation_mm": float(latest["precipitation"]),
            "temperature_c": float(latest["temperature_2m"]),
            "humidity_pct": float(latest["relative_humidity_2m"]),
            "pressure_hpa": float(latest["surface_pressure"]),
            "wind_speed_kmh": float(latest["wind_speed_10m"]),
        })
    return pd.DataFrame(rows)


def load_optional_dem_elevation(lat: float, lon: float, fallback_m: float) -> float:
    dem_path = DATA_RAW_DIR / "bengaluru_dem.tif"
    if not dem_path.exists():
        return fallback_m
    import rasterio

    with rasterio.open(dem_path) as src:
        vals = list(src.sample([(lon, lat)]))
        if vals and vals[0][0] is not None:
            return float(vals[0][0])
    return fallback_m


def load_optional_imd_or_gpm_csv(filename: str = "imd_gpm_rainfall.csv") -> pd.DataFrame | None:
    path: Path = DATA_RAW_DIR / filename
    if not path.exists():
        return None
    return pd.read_csv(path)
