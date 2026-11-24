"""SQLAlchemy ORM models for ${DB_NAME} (urban_traffic_db)."""

from __future__ import annotations

from datetime import date, datetime, timezone


def utc_now() -> datetime:
    """Timezone-naive UTC timestamp for the naive DateTime columns in this schema."""
    return datetime.now(timezone.utc).replace(tzinfo=None)

from sqlalchemy import (
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class TrafficSensor(Base):
    __tablename__ = "traffic_sensors"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    sensor_id: Mapped[int] = mapped_column(Integer, unique=True, nullable=False, index=True)
    latitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    longitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    road_name: Mapped[str | None] = mapped_column(String(200), nullable=True)
    region: Mapped[str | None] = mapped_column(String(120), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utc_now)

    observations: Mapped[list["TrafficObservation"]] = relationship(back_populates="sensor")
    predictions: Mapped[list["TrafficPrediction"]] = relationship(back_populates="sensor")


class TrafficObservation(Base):
    __tablename__ = "traffic_observations"
    __table_args__ = (
        UniqueConstraint("sensor_id", "timestamp", name="uq_observation_sensor_timestamp"),
        Index("ix_observation_timestamp", "timestamp"),
        Index("ix_observation_sensor_timestamp", "sensor_id", "timestamp"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    sensor_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("traffic_sensors.id", ondelete="CASCADE"), nullable=False
    )
    timestamp: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    observed_speed: Mapped[float | None] = mapped_column(Float, nullable=True)
    observed_volume: Mapped[float | None] = mapped_column(Float, nullable=True)
    occupancy: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utc_now)

    sensor: Mapped[TrafficSensor] = relationship(back_populates="observations")


class TrafficPrediction(Base):
    __tablename__ = "traffic_predictions"
    __table_args__ = (
        Index("ix_prediction_reference", "reference_timestamp"),
        Index("ix_prediction_sensor_horizon", "sensor_id", "horizon_minutes"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    sensor_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("traffic_sensors.id", ondelete="CASCADE"), nullable=False
    )
    reference_timestamp: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    prediction_timestamp: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    horizon_minutes: Mapped[int] = mapped_column(Integer, nullable=False)
    predicted_speed: Mapped[float] = mapped_column(Float, nullable=False)
    congestion_level: Mapped[str] = mapped_column(String(40), nullable=False)
    model_name: Mapped[str] = mapped_column(String(80), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utc_now)

    sensor: Mapped[TrafficSensor] = relationship(back_populates="predictions")


class ModelTrainingRun(Base):
    __tablename__ = "model_training_runs"
    __table_args__ = (Index("ix_training_run_started", "started_at"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_name: Mapped[str] = mapped_column(String(80), nullable=False)
    dataset_name: Mapped[str] = mapped_column(String(80), nullable=False)
    epochs: Mapped[int] = mapped_column(Integer, nullable=False)
    learning_rate: Mapped[float] = mapped_column(Float, nullable=False)
    training_loss: Mapped[float] = mapped_column(Float, nullable=False)
    validation_loss: Mapped[float] = mapped_column(Float, nullable=False)
    test_mae: Mapped[float | None] = mapped_column(Float, nullable=True)
    test_rmse: Mapped[float | None] = mapped_column(Float, nullable=True)
    test_mape: Mapped[float | None] = mapped_column(Float, nullable=True)
    test_r2: Mapped[float | None] = mapped_column(Float, nullable=True)
    started_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utc_now)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    status: Mapped[str] = mapped_column(String(30), nullable=False, default="completed")

    metrics: Mapped[list["ModelMetric"]] = relationship(back_populates="run")


class ModelMetric(Base):
    __tablename__ = "model_metrics"
    __table_args__ = (
        UniqueConstraint("training_run_id", "horizon_minutes", name="uq_metric_run_horizon"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    training_run_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("model_training_runs.id", ondelete="CASCADE"), nullable=False
    )
    horizon_minutes: Mapped[int] = mapped_column(Integer, nullable=False)
    mae: Mapped[float] = mapped_column(Float, nullable=False)
    rmse: Mapped[float] = mapped_column(Float, nullable=False)
    mape: Mapped[float | None] = mapped_column(Float, nullable=True)
    r2: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utc_now)

    run: Mapped[ModelTrainingRun] = relationship(back_populates="metrics")


# --- India (Bangalore) daily data — separate tables, never METR-LA tables ----

class IndiaDailyObservation(Base):
    """Real area-day aggregates from the verified India CSV."""

    __tablename__ = "india_daily_observations"
    __table_args__ = (
        UniqueConstraint("area", "date", name="uq_india_daily_area_date"),
        Index("ix_india_daily_date", "date"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    area: Mapped[str] = mapped_column(String(80), nullable=False)
    date: Mapped[date] = mapped_column(Date, nullable=False)
    observations: Mapped[int] = mapped_column(Integer, nullable=False)
    mean_speed_mph: Mapped[float] = mapped_column(Float, nullable=False)
    mean_congestion_index: Mapped[float] = mapped_column(Float, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utc_now)


class IndiaPrediction(Base):
    """Next-day India forecasts from the separate India MLP."""

    __tablename__ = "india_next_day_predictions"
    __table_args__ = (
        UniqueConstraint(
            "area", "target_date", "model_name", name="uq_india_prediction_area_date_model"
        ),
        Index("ix_india_prediction_target", "target_date"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    area: Mapped[str] = mapped_column(String(80), nullable=False)
    target_date: Mapped[date] = mapped_column(Date, nullable=False)
    predicted_speed_mph: Mapped[float] = mapped_column(Float, nullable=False)
    predicted_congestion_index: Mapped[float] = mapped_column(Float, nullable=False)
    congestion_band: Mapped[str] = mapped_column(String(60), nullable=False)
    model_name: Mapped[str] = mapped_column(String(80), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utc_now)
