import numpy as np
import pandas as pd
import joblib
from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, accuracy_score

from src.config import DATA_RAW_DIR, SAVED_MODELS_DIR

DEPTH_MODEL_PATH = SAVED_MODELS_DIR / "xgb_flood_depth.joblib"
RISK_MODEL_PATH = SAVED_MODELS_DIR / "rf_flood_risk.joblib"

FLOOD_FEATURES = ["rain_3h_mm", "elevation_m", "drainage_dist_m", "impervious_pct"]


def _classify_risk_label(depth_cm: float) -> str:
    if depth_cm < 15.0:
        return "Low"
    if depth_cm < 45.0:
        return "Medium"
    return "High"


def _load_or_bootstrap_flood_dataset() -> tuple[pd.DataFrame, str]:
    real_csv = DATA_RAW_DIR / "bengaluru_flood_history.csv"
    if real_csv.exists():
        df = pd.read_csv(real_csv)
        return df, "Real historical CSV"

    rng = np.random.default_rng(42)
    n = 1500
    rain_3h = rng.uniform(0.0, 140.0, n)
    elev = rng.uniform(865.0, 925.0, n)
    drain_dist = rng.uniform(50.0, 500.0, n)
    impervious = rng.uniform(60.0, 95.0, n)

    elev_factor = np.clip((920.0 - elev) / 55.0, 0.05, 1.2)
    drain_factor = np.clip(1.0 - (drain_dist / 550.0), 0.1, 1.0)
    runoff_coeff = impervious / 100.0

    depth_cm = np.clip(
        0.55 * rain_3h * runoff_coeff * (0.6 + elev_factor) * (0.5 + drain_factor)
        + rng.normal(0, 2.5, n),
        0.0,
        140.0,
    )
    df = pd.DataFrame({
        "rain_3h_mm": rain_3h,
        "elevation_m": elev,
        "drainage_dist_m": drain_dist,
        "impervious_pct": impervious,
        "depth_cm": depth_cm,
    })
    df["risk_level"] = df["depth_cm"].apply(_classify_risk_label)
    return df, "Bootstrapped physical runoff dataset (replace with real CSV when available)"


def train_flood_models() -> dict:
    df, source_note = _load_or_bootstrap_flood_dataset()
    X = df[FLOOD_FEATURES]
    y_depth = df["depth_cm"]
    y_risk = df["risk_level"]

    X_train, X_test, yd_train, yd_test, yr_train, yr_test = train_test_split(
        X, y_depth, y_risk, test_size=0.2, random_state=42
    )

    xgb_reg = XGBRegressor(
        n_estimators=150,
        max_depth=5,
        learning_rate=0.08,
        random_state=42,
    )
    xgb_reg.fit(X_train, yd_train)
    depth_preds = xgb_reg.predict(X_test)
    depth_mae = float(mean_absolute_error(yd_test, depth_preds))

    rf_clf = RandomForestClassifier(n_estimators=150, random_state=42)
    rf_clf.fit(X_train, yr_train)
    risk_preds = rf_clf.predict(X_test)
    risk_acc = float(accuracy_score(yr_test, risk_preds))

    joblib.dump(xgb_reg, DEPTH_MODEL_PATH)
    joblib.dump(rf_clf, RISK_MODEL_PATH)

    return {
        "data_source": source_note,
        "depth_mae_cm": round(depth_mae, 2),
        "risk_accuracy": round(risk_acc, 4),
    }


def predict_zone_flood(
    rain_3h_mm: float,
    elevation_m: float,
    drainage_dist_m: float,
    impervious_pct: float,
) -> dict:
    xgb_reg = joblib.load(DEPTH_MODEL_PATH)
    rf_clf = joblib.load(RISK_MODEL_PATH)

    X_in = pd.DataFrame([{
        "rain_3h_mm": rain_3h_mm,
        "elevation_m": elevation_m,
        "drainage_dist_m": drainage_dist_m,
        "impervious_pct": impervious_pct,
    }])

    depth_cm = float(np.clip(xgb_reg.predict(X_in)[0], 0.0, 200.0))
    risk_level = str(rf_clf.predict(X_in)[0])
    extent_sqkm = round(max(0.05, (depth_cm / 45.0) * (1.2 - drainage_dist_m / 1000.0)), 2)

    return {
        "predicted_depth_cm": round(depth_cm, 1),
        "predicted_extent_sqkm": extent_sqkm,
        "risk_level": risk_level,
    }
