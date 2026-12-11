from datetime import datetime, timezone
import pandas as pd
from sqlalchemy import (
    create_engine,
    Column,
    Integer,
    Float,
    String,
    DateTime,
    Text,
)
from sqlalchemy.orm import declarative_base, sessionmaker
from src.config import DATABASE_URL

engine = create_engine(DATABASE_URL, pool_pre_ping=True, pool_recycle=3600, future=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
Base = declarative_base()


class WeatherObservation(Base):
    __tablename__ = "weather_observations"
    id = Column(Integer, primary_key=True, autoincrement=True, index=True)
    observed_at = Column(DateTime(timezone=True), index=True, nullable=False)
    zone = Column(String(100), nullable=False)
    latitude = Column(Float, nullable=False)
    longitude = Column(Float, nullable=False)
    rainfall_mm = Column(Float, nullable=False)
    temperature_c = Column(Float, nullable=True)
    humidity_pct = Column(Float, nullable=True)
    pressure_hpa = Column(Float, nullable=True)
    wind_speed_kmh = Column(Float, nullable=True)
    source = Column(String(50), default="Open-Meteo")


class RainfallForecast(Base):
    __tablename__ = "rainfall_forecasts"
    id = Column(Integer, primary_key=True, autoincrement=True, index=True)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    zone = Column(String(100), nullable=False)
    rain_t1_mm = Column(Float, nullable=False)
    rain_t2_mm = Column(Float, nullable=False)
    rain_t3_mm = Column(Float, nullable=False)
    total_3h_mm = Column(Float, nullable=False)


class FloodPrediction(Base):
    __tablename__ = "flood_predictions"
    id = Column(Integer, primary_key=True, autoincrement=True, index=True)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    zone = Column(String(100), nullable=False)
    latitude = Column(Float, nullable=False)
    longitude = Column(Float, nullable=False)
    forecast_3h_rain_mm = Column(Float, nullable=False)
    predicted_depth_cm = Column(Float, nullable=False)
    predicted_extent_sqkm = Column(Float, nullable=False)
    risk_level = Column(String(20), nullable=False)


class EarlyWarning(Base):
    __tablename__ = "early_warnings"
    id = Column(Integer, primary_key=True, autoincrement=True, index=True)
    issued_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    zone = Column(String(100), nullable=False)
    risk_level = Column(String(20), nullable=False)
    predicted_depth_cm = Column(Float, nullable=False)
    message = Column(Text, nullable=False)


def init_db() -> None:
    Base.metadata.create_all(bind=engine)


def save_flood_predictions(records: list[dict]) -> None:
    session = SessionLocal()
    try:
        for r in records:
            session.add(
                FloodPrediction(
                    zone=r["zone"],
                    latitude=r["lat"],
                    longitude=r["lon"],
                    forecast_3h_rain_mm=r["forecast_3h_rain_mm"],
                    predicted_depth_cm=r["predicted_depth_cm"],
                    predicted_extent_sqkm=r["predicted_extent_sqkm"],
                    risk_level=r["risk_level"],
                )
            )
            if r["risk_level"] in ("Medium", "High"):
                session.add(
                    EarlyWarning(
                        zone=r["zone"],
                        risk_level=r["risk_level"],
                        predicted_depth_cm=r["predicted_depth_cm"],
                        message=r["alert_message"],
                    )
                )
        session.commit()
    finally:
        session.close()


def save_rainfall_forecasts(records: list[dict]) -> None:
    session = SessionLocal()
    try:
        for r in records:
            session.add(
                RainfallForecast(
                    zone=r["zone"],
                    rain_t1_mm=r["rain_t1_mm"],
                    rain_t2_mm=r["rain_t2_mm"],
                    rain_t3_mm=r["rain_t3_mm"],
                    total_3h_mm=r["total_3h_mm"],
                )
            )
        session.commit()
    finally:
        session.close()


def fetch_recent_predictions(limit: int = 100) -> pd.DataFrame:
    query = f"SELECT * FROM flood_predictions ORDER BY created_at DESC LIMIT {int(limit)}"
    return pd.read_sql(query, engine)


def fetch_recent_warnings(limit: int = 50) -> pd.DataFrame:
    query = f"SELECT * FROM early_warnings ORDER BY issued_at DESC LIMIT {int(limit)}"
    return pd.read_sql(query, engine)
