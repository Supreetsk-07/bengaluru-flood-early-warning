import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

DATA_RAW_DIR = BASE_DIR / "data" / "raw"
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"
SAVED_MODELS_DIR = BASE_DIR / "saved_models"

for _d in (DATA_RAW_DIR, DATA_PROCESSED_DIR, SAVED_MODELS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "mysql+pymysql://root:root@localhost:3306/bengaluru_flood_db",
)
API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")

BENGALURU_CENTER = (12.9716, 77.5946)
BENGALURU_BBOX = {
    "min_lat": 12.83,
    "max_lat": 13.14,
    "min_lon": 77.46,
    "max_lon": 77.78,
}

BENGALURU_ZONES = [
    {"zone": "Bellandur - ORR", "lat": 12.9279, "lon": 77.6762, "elevation_m": 872.0, "drainage_dist_m": 120.0, "impervious_pct": 84.0},
    {"zone": "Koramangala", "lat": 12.9352, "lon": 77.6245, "elevation_m": 884.0, "drainage_dist_m": 180.0, "impervious_pct": 88.0},
    {"zone": "Silk Board - HSR", "lat": 12.9177, "lon": 77.6238, "elevation_m": 879.0, "drainage_dist_m": 140.0, "impervious_pct": 89.0},
    {"zone": "Whitefield", "lat": 12.9698, "lon": 77.7500, "elevation_m": 890.0, "drainage_dist_m": 260.0, "impervious_pct": 78.0},
    {"zone": "Varthur", "lat": 12.9406, "lon": 77.7469, "elevation_m": 868.0, "drainage_dist_m": 95.0, "impervious_pct": 72.0},
    {"zone": "KR Puram", "lat": 13.0012, "lon": 77.6962, "elevation_m": 896.0, "drainage_dist_m": 210.0, "impervious_pct": 82.0},
    {"zone": "Hebbal", "lat": 13.0358, "lon": 77.5970, "elevation_m": 892.0, "drainage_dist_m": 160.0, "impervious_pct": 80.0},
    {"zone": "Yelahanka", "lat": 13.1007, "lon": 77.5963, "elevation_m": 910.0, "drainage_dist_m": 320.0, "impervious_pct": 68.0},
    {"zone": "Majestic (CBD)", "lat": 12.9767, "lon": 77.5713, "elevation_m": 918.0, "drainage_dist_m": 400.0, "impervious_pct": 93.0},
    {"zone": "Jayanagar", "lat": 12.9308, "lon": 77.5838, "elevation_m": 915.0, "drainage_dist_m": 450.0, "impervious_pct": 79.0},
    {"zone": "Nayandahalli", "lat": 12.9436, "lon": 77.5236, "elevation_m": 886.0, "drainage_dist_m": 150.0, "impervious_pct": 83.0},
    {"zone": "Electronic City", "lat": 12.8452, "lon": 77.6602, "elevation_m": 904.0, "drainage_dist_m": 350.0, "impervious_pct": 76.0},
]

LSTM_LOOKBACK_HOURS = 24
LSTM_FORECAST_HOURS = 3
