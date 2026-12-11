import numpy as np
import joblib
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.config import LSTM_FORECAST_HOURS, LSTM_LOOKBACK_HOURS, SAVED_MODELS_DIR
from src.data.weather_api import fetch_historical_weather, fetch_live_hourly_weather
from src.data.preprocessing import FEATURE_COLS, build_lstm_sequences, clean_weather_dataframe

LSTM_MODEL_PATH = SAVED_MODELS_DIR / "bengaluru_lstm_rainfall.keras"
SCALER_PATH = SAVED_MODELS_DIR / "weather_scaler.joblib"


def build_lstm_model(n_features: int = len(FEATURE_COLS)) -> tf.keras.Model:
    model = Sequential([
        Input(shape=(LSTM_LOOKBACK_HOURS, n_features)),
        LSTM(64, return_sequences=True),
        Dropout(0.2),
        LSTM(32),
        Dropout(0.2),
        Dense(16, activation="relu"),
        Dense(LSTM_FORECAST_HOURS, activation="relu"),
    ])
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return model


def train_lstm_model(days_back: int = 180, epochs: int = 20, batch_size: int = 32) -> dict:
    df = fetch_historical_weather(days_back=days_back)
    X, y, scaler = build_lstm_sequences(df, fit_scaler=True)

    split_idx = int(len(X) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    model = build_lstm_model(X.shape[2])
    early_stop = EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)
    model.fit(
        X_train,
        y_train,
        validation_data=(X_test, y_test),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stop],
        verbose=1,
    )
    model.save(LSTM_MODEL_PATH)

    preds_scaled = model.predict(X_test, verbose=0)
    rain_min = scaler.data_min_[0]
    rain_max = scaler.data_max_[0]
    scale_range = max(rain_max - rain_min, 1e-6)

    preds_mm = preds_scaled * scale_range + rain_min
    actual_mm = y_test * scale_range + rain_min

    mae = float(mean_absolute_error(actual_mm, preds_mm))
    rmse = float(np.sqrt(mean_squared_error(actual_mm, preds_mm)))
    return {"mae_mm": round(mae, 4), "rmse_mm": round(rmse, 4), "test_samples": len(X_test)}


def predict_next_3h_rainfall(lat: float, lon: float) -> dict:
    model = load_model(LSTM_MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    df = fetch_live_hourly_weather(lat=lat, lon=lon, past_days=2, forecast_days=1)
    cleaned = clean_weather_dataframe(df)
    recent_24 = cleaned[FEATURE_COLS].tail(LSTM_LOOKBACK_HOURS).values.astype(np.float32)

    scaled_seq = scaler.transform(recent_24)
    X_input = np.expand_dims(scaled_seq, axis=0)
    pred_scaled = model.predict(X_input, verbose=0)[0]

    rain_min = scaler.data_min_[0]
    rain_max = scaler.data_max_[0]
    scale_range = max(rain_max - rain_min, 1e-6)
    pred_mm = np.clip(pred_scaled * scale_range + rain_min, 0.0, None)

    return {
        "rain_t1_mm": round(float(pred_mm[0]), 2),
        "rain_t2_mm": round(float(pred_mm[1]), 2),
        "rain_t3_mm": round(float(pred_mm[2]), 2),
        "total_3h_mm": round(float(np.sum(pred_mm)), 2),
    }
