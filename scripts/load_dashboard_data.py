"""Загружает готовые артефакты ML в PostgreSQL для Apache Superset."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, inspect, text


TABLES = (
    "customer_segments",
    "segment_profiles",
    "uplift_predictions",
    "selected_offers",
    "summary_metrics",
)


def read_table(artifacts_dir: Path, table: str) -> pd.DataFrame:
    parquet_path = artifacts_dir / f"{table}.parquet"
    csv_path = artifacts_dir / f"{table}.csv"

    if parquet_path.exists():
        return pd.read_parquet(parquet_path)
    if csv_path.exists():
        return pd.read_csv(csv_path)
    raise FileNotFoundError(
        f"Для {table} нужен {parquet_path.name} или {csv_path.name}"
    )


def read_summary(artifacts_dir: Path) -> pd.DataFrame:
    json_path = artifacts_dir / "summary_metrics.json"
    if json_path.exists():
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        return pd.DataFrame([{"snapshot_id": 1, **payload}])
    return read_table(artifacts_dir, "summary_metrics")


def validate_columns(
    table: str, frame: pd.DataFrame, required: list[str]
) -> pd.DataFrame:
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"{table}: отсутствуют колонки {missing}")
    return frame[required]


def main() -> None:
    database_url = os.environ.get(
        "DATABASE_URL",
        "postgresql+psycopg2://cashback:cashback@localhost:5432/cashback",
    )
    artifacts_dir = Path(os.environ.get("ARTIFACTS_DIR", "artifacts"))

    frames = {
        table: (
            read_summary(artifacts_dir)
            if table == "summary_metrics"
            else read_table(artifacts_dir, table)
        )
        for table in TABLES
    }

    engine = create_engine(database_url, pool_pre_ping=True)
    with engine.begin() as connection:
        inspector = inspect(connection)
        for table, frame in frames.items():
            columns = [
                column["name"]
                for column in inspector.get_columns(table, schema="dashboard")
                if column["name"] != "updated_at"
            ]
            frames[table] = validate_columns(table, frame, columns)

        for table, frame in frames.items():
            connection.execute(text(f"TRUNCATE TABLE dashboard.{table}"))
            frame.to_sql(
                table,
                connection,
                schema="dashboard",
                if_exists="append",
                index=False,
                chunksize=1_000,
                method="multi",
            )
            print(f"dashboard.{table}: загружено строк — {len(frame)}")


if __name__ == "__main__":
    main()
