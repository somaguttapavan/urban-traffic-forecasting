"""Database operations used by the import pipeline, backend and dashboard."""

from __future__ import annotations

from datetime import date, datetime
from io import StringIO
from typing import Any, Iterable

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from database.connection import get_engine, session_scope
from database.models import (
    IndiaDailyObservation,
    IndiaPrediction,
    ModelMetric,
    utc_now,
    ModelTrainingRun,
    TrafficObservation,
    TrafficPrediction,
    TrafficSensor,
)


def upsert_sensors(sensors: Iterable[dict[str, Any]], session: Session) -> int:
    """Insert sensor metadata, ignoring sensors that already exist."""
    values = list(sensors)
    if not values:
        return 0
    statement = pg_insert(TrafficSensor).values(values)
    statement = statement.on_conflict_do_nothing(index_elements=["sensor_id"])
    result = session.execute(statement.returning(TrafficSensor.id))
    return len(result.scalars().all())


def sensor_id_map(session: Session) -> dict[int, int]:
    """Physical sensor_id -> database primary key."""
    return {
        int(physical): int(primary)
        for physical, primary in session.execute(
            select(TrafficSensor.sensor_id, TrafficSensor.id)
        )
    }


def bulk_insert_observations(
    rows: Iterable[tuple[int, datetime, float | None]],
) -> tuple[int, int]:
    """COPY observations through a staging table; return (inserted, skipped).

    Uses a temporary staging table plus INSERT ... ON CONFLICT DO NOTHING so
    repeat imports never create duplicate (sensor, timestamp) observations.
    """
    total = 0
    engine = get_engine()
    with engine.raw_connection() as connection:
        cursor = connection.cursor()
        try:
            cursor.execute(
                "CREATE TEMP TABLE stg_observations ("
                "sensor_id integer, timestamp timestamp, observed_speed double precision"
                ") ON COMMIT DROP"
            )
            buffer = StringIO()
            with cursor.copy(
                "COPY stg_observations (sensor_id, timestamp, observed_speed) "
                "FROM STDIN WITH (FORMAT csv)"
            ) as copy:
                for sensor_id, timestamp, speed in rows:
                    speed_text = "" if speed is None else f"{float(speed):.4f}"
                    buffer.write(f"{sensor_id},{timestamp.isoformat(sep=' ')},{speed_text}\n")
                    total += 1
                    if buffer.tell() >= 1_000_000:
                        copy.write(buffer.getvalue())
                        buffer.seek(0)
                        buffer.truncate(0)
                if buffer.tell():
                    copy.write(buffer.getvalue())
            if total == 0:
                connection.rollback()
                return 0, 0
            cursor.execute(
                """
                INSERT INTO traffic_observations (sensor_id, timestamp, observed_speed, created_at)
                SELECT DISTINCT ON (sensor_id, timestamp)
                    sensor_id, timestamp, observed_speed, NOW()
                FROM stg_observations
                ORDER BY sensor_id, timestamp
                ON CONFLICT (sensor_id, timestamp) DO NOTHING
                """
            )
            inserted = int(cursor.rowcount)
            connection.commit()
            return inserted, total - inserted
        except Exception:
            connection.rollback()
            raise
        finally:
            cursor.close()


def insert_prediction(
    session: Session,
    sensor_primary_id: int,
    reference_timestamp: datetime,
    prediction_timestamp: datetime,
    horizon_minutes: int,
    predicted_speed: float,
    congestion_level: str,
    model_name: str,
) -> int:
    prediction = TrafficPrediction(
        sensor_id=sensor_primary_id,
        reference_timestamp=reference_timestamp,
        prediction_timestamp=prediction_timestamp,
        horizon_minutes=horizon_minutes,
        predicted_speed=float(predicted_speed),
        congestion_level=congestion_level,
        model_name=model_name,
    )
    session.add(prediction)
    session.flush()
    return int(prediction.id)


def insert_training_run(
    session: Session,
    model_name: str,
    dataset_name: str,
    epochs: int,
    learning_rate: float,
    training_loss: float,
    validation_loss: float,
    test_mae: float | None = None,
    test_rmse: float | None = None,
    test_mape: float | None = None,
    test_r2: float | None = None,
    status: str = "completed",
) -> int:
    run = ModelTrainingRun(
        model_name=model_name,
        dataset_name=dataset_name,
        epochs=epochs,
        learning_rate=learning_rate,
        training_loss=training_loss,
        validation_loss=validation_loss,
        test_mae=test_mae,
        test_rmse=test_rmse,
        test_mape=test_mape,
        test_r2=test_r2,
        status=status,
        completed_at=utc_now(),
    )
    session.add(run)
    session.flush()
    return int(run.id)


def insert_model_metrics(session: Session, run_id: int, metrics: dict[int, dict[str, float]]) -> int:
    values = [
        {
            "training_run_id": run_id,
            "horizon_minutes": horizon,
            "mae": values["mae"],
            "rmse": values["rmse"],
            "mape": values.get("mape"),
            "r2": values.get("r2"),
        }
        for horizon, values in metrics.items()
    ]
    statement = pg_insert(ModelMetric).values(values)
    statement = statement.on_conflict_do_nothing(
        index_elements=["training_run_id", "horizon_minutes"]
    )
    return int(session.execute(statement).rowcount)


def record_evaluation(
    model_name: str,
    dataset_name: str,
    epochs: int,
    learning_rate: float,
    training_loss: float,
    validation_loss: float,
    metrics_by_horizon: dict[int, dict[str, float]],
) -> int:
    """Store one training run and its per-horizon metrics transactionally."""
    normalized: dict[int, dict[str, float]] = {}
    for key, value in metrics_by_horizon.items():
        if key in (30, "30_min"):
            normalized[30] = value
        elif key in (60, "60_min"):
            normalized[60] = value
    horizon_30 = normalized.get(30, {})
    horizon_60 = normalized.get(60, {})
    with session_scope() as session:
        run_id = insert_training_run(
            session,
            model_name=model_name,
            dataset_name=dataset_name,
            epochs=epochs,
            learning_rate=learning_rate,
            training_loss=training_loss,
            validation_loss=validation_loss,
            test_mae=horizon_30.get("mae"),
            test_rmse=horizon_30.get("rmse"),
            test_mape=horizon_30.get("mape"),
            test_r2=horizon_30.get("r2"),
        )
        insert_model_metrics(session, run_id, normalized)
        return run_id


def observation_count() -> int:
    with session_scope() as session:
        return int(session.scalar(select(func.count(TrafficObservation.id))) or 0)


def prediction_count() -> int:
    with session_scope() as session:
        return int(session.scalar(select(func.count(TrafficPrediction.id))) or 0)


def sensor_count() -> int:
    with session_scope() as session:
        return int(session.scalar(select(func.count(TrafficSensor.id))) or 0)


def latest_observations(limit: int = 5_000) -> list[dict[str, Any]]:
    with session_scope() as session:
        rows = session.execute(
            select(
                TrafficSensor.sensor_id,
                TrafficObservation.timestamp,
                TrafficObservation.observed_speed,
            )
            .join(TrafficSensor, TrafficObservation.sensor_id == TrafficSensor.id)
            .order_by(TrafficObservation.timestamp.desc())
            .limit(limit)
        )
        return [
            {
                "sensor_id": int(row[0]),
                "timestamp": row[1],
                "observed_speed": row[2],
            }
            for row in rows
        ]


def list_predictions(
    sensor_id: int | None = None,
    horizon_minutes: int | None = None,
    congestion_level: str | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
    limit: int = 1_000,
) -> list[dict[str, Any]]:
    with session_scope() as session:
        statement = (
            select(
                TrafficPrediction.id,
                TrafficSensor.sensor_id,
                TrafficPrediction.reference_timestamp,
                TrafficPrediction.prediction_timestamp,
                TrafficPrediction.horizon_minutes,
                TrafficPrediction.predicted_speed,
                TrafficPrediction.congestion_level,
                TrafficPrediction.model_name,
                TrafficPrediction.created_at,
            )
            .join(TrafficSensor, TrafficPrediction.sensor_id == TrafficSensor.id)
            .order_by(TrafficPrediction.created_at.desc())
            .limit(limit)
        )
        if sensor_id is not None:
            statement = statement.where(TrafficSensor.sensor_id == sensor_id)
        if horizon_minutes is not None:
            statement = statement.where(TrafficPrediction.horizon_minutes == horizon_minutes)
        if congestion_level:
            statement = statement.where(TrafficPrediction.congestion_level == congestion_level)
        if start is not None:
            statement = statement.where(TrafficPrediction.reference_timestamp >= start)
        if end is not None:
            statement = statement.where(TrafficPrediction.reference_timestamp <= end)
        columns = (
            "id", "sensor_id", "reference_timestamp", "prediction_timestamp",
            "horizon_minutes", "predicted_speed", "congestion_level", "model_name", "created_at",
        )
        return [dict(zip(columns, row)) for row in session.execute(statement)]


def training_history(limit: int = 20) -> list[dict[str, Any]]:
    with session_scope() as session:
        rows = session.execute(
            select(
                ModelTrainingRun.id,
                ModelTrainingRun.model_name,
                ModelTrainingRun.dataset_name,
                ModelTrainingRun.epochs,
                ModelTrainingRun.validation_loss,
                ModelTrainingRun.test_mae,
                ModelTrainingRun.test_rmse,
                ModelTrainingRun.status,
                ModelTrainingRun.completed_at,
            )
            .order_by(ModelTrainingRun.completed_at.desc())
            .limit(limit)
        )
        columns = (
            "id", "model_name", "dataset_name", "epochs", "validation_loss",
            "test_mae", "test_rmse", "status", "completed_at",
        )
        return [dict(zip(columns, row)) for row in rows]


def prediction_with_actual(prediction_id: int) -> dict[str, Any] | None:
    """Join a saved forecast to the real observation at its target timestamp."""
    with session_scope() as session:
        row = session.execute(
            select(
                TrafficPrediction.id,
                TrafficSensor.sensor_id,
                TrafficPrediction.reference_timestamp,
                TrafficPrediction.prediction_timestamp,
                TrafficPrediction.horizon_minutes,
                TrafficPrediction.predicted_speed,
                TrafficObservation.observed_speed,
            )
            .join(TrafficSensor, TrafficPrediction.sensor_id == TrafficSensor.id)
            .outerjoin(
                TrafficObservation,
                (TrafficObservation.sensor_id == TrafficPrediction.sensor_id)
                & (TrafficObservation.timestamp == TrafficPrediction.prediction_timestamp),
            )
            .where(TrafficPrediction.id == prediction_id)
        ).first()
        if row is None:
            return None
        columns = (
            "id", "sensor_id", "reference_timestamp", "prediction_timestamp",
            "horizon_minutes", "predicted_speed", "observed_speed",
        )
        return dict(zip(columns, row))


# --- India (Bangalore) daily data — separate tables, never METR-LA tables ----

def bulk_insert_india_observations(
    rows: Iterable[tuple[str, date, int, float, float]],
) -> tuple[int, int]:
    """Insert real area-day aggregates; return (inserted, skipped)."""
    values = [
        {
            "area": area,
            "date": day,
            "observations": int(observations),
            "mean_speed_mph": float(mean_speed),
            "mean_congestion_index": float(mean_congestion),
        }
        for area, day, observations, mean_speed, mean_congestion in rows
    ]
    if not values:
        return 0, 0
    with session_scope() as session:
        statement = pg_insert(IndiaDailyObservation).values(values)
        statement = statement.on_conflict_do_nothing(index_elements=["area", "date"])
        inserted_ids = session.execute(
            statement.returning(IndiaDailyObservation.id)
        ).scalars().all()
    inserted = len(inserted_ids)
    return inserted, len(values) - inserted


def insert_india_prediction(
    area: str,
    target_date: date,
    predicted_speed_mph: float,
    predicted_congestion_index: float,
    congestion_band: str,
    model_name: str,
) -> int | None:
    """Save one next-day India prediction; return its id, or None if already saved."""
    with session_scope() as session:
        statement = pg_insert(IndiaPrediction).values(
            area=area,
            target_date=target_date,
            predicted_speed_mph=float(predicted_speed_mph),
            predicted_congestion_index=float(predicted_congestion_index),
            congestion_band=congestion_band,
            model_name=model_name,
        )
        statement = statement.on_conflict_do_nothing(
            index_elements=["area", "target_date", "model_name"]
        )
        result = session.execute(statement.returning(IndiaPrediction.id)).scalar_one_or_none()
        return int(result) if result is not None else None


def india_observation_count() -> int:
    with session_scope() as session:
        return int(session.scalar(select(func.count(IndiaDailyObservation.id))) or 0)


def india_prediction_count() -> int:
    with session_scope() as session:
        return int(session.scalar(select(func.count(IndiaPrediction.id))) or 0)


def recent_india_observations(limit: int = 100) -> list[dict[str, Any]]:
    with session_scope() as session:
        rows = session.execute(
            select(
                IndiaDailyObservation.area,
                IndiaDailyObservation.date,
                IndiaDailyObservation.observations,
                IndiaDailyObservation.mean_speed_mph,
                IndiaDailyObservation.mean_congestion_index,
            )
            .order_by(IndiaDailyObservation.date.desc(), IndiaDailyObservation.area)
            .limit(limit)
        )
        columns = ("area", "date", "observations", "mean_speed_mph", "mean_congestion_index")
        return [dict(zip(columns, row)) for row in rows]


def list_india_predictions(limit: int = 100) -> list[dict[str, Any]]:
    with session_scope() as session:
        rows = session.execute(
            select(
                IndiaPrediction.id,
                IndiaPrediction.area,
                IndiaPrediction.target_date,
                IndiaPrediction.predicted_speed_mph,
                IndiaPrediction.predicted_congestion_index,
                IndiaPrediction.congestion_band,
                IndiaPrediction.model_name,
                IndiaPrediction.created_at,
            )
            .order_by(IndiaPrediction.created_at.desc())
            .limit(limit)
        )
        columns = (
            "id", "area", "target_date", "predicted_speed_mph",
            "predicted_congestion_index", "congestion_band", "model_name", "created_at",
        )
        return [dict(zip(columns, row)) for row in rows]
