import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import joblib
from src.config import (
    BENGALURU_ZONES,
    DATA_PROCESSED_DIR,
    LSTM_LOOKBACK_HOURS,
    LSTM_FORECAST_HOURS,
    SAVED_MODELS_DIR,
)
from src.data.weather_api import load_optional_dem_elevation

FEATURE_COLS = [
    "rain",
    "temperature_2m",
    "relative_humidity_2m",
    "surface_pressure",
    "wind_speed_10m",
]


def clean_weather_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.sort_values("time").drop_duplicates(subset=["time"])
    for col in FEATURE_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df[FEATURE_COLS] = df[FEATURE_COLS].interpolate(method="linear").bfill().ffill()
    df.to_csv(DATA_PROCESSED_DIR / "cleaned_bengaluru_weather.csv", index=False)
    return df


def build_lstm_sequences(
    df: pd.DataFrame,
    lookback: int = LSTM_LOOKBACK_HOURS,
    horizon: int = LSTM_FORECAST_HOURS,
    fit_scaler: bool = True,
):
    cleaned = clean_weather_dataframe(df)
    values = cleaned[FEATURE_COLS].values.astype(np.float32)

    scaler_path = SAVED_MODELS_DIR / "weather_scaler.joblib"
    if fit_scaler:
        scaler = MinMaxScaler()
        scaled = scaler.fit_transform(values)
        joblib.dump(scaler, scaler_path)
    else:
        scaler = joblib.load(scaler_path)
        scaled = scaler.transform(values)

    X, y = [], []
    for i in range(lookback, len(scaled) - horizon + 1):
        X.append(scaled[i - lookback : i])
        y.append(scaled[i : i + horizon, 0])

    return np.array(X), np.array(y), scaler


def build_zone_geospatial_features() -> pd.DataFrame:
    rows = []
    for z in BENGALURU_ZONES:
        elev = load_optional_dem_elevation(z["lat"], z["lon"], z["elevation_m"])
        rows.append({
            "zone": z["zone"],
            "lat": z["lat"],
            "lon": z["lon"],
            "elevation_m": elev,
            "drainage_dist_m": z["drainage_dist_m"],
            "impervious_pct": z["impervious_pct"],
        })
    return pd.DataFrame(rows)
