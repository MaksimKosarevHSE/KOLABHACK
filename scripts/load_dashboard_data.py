"""Загружает готовые артефакты ML в PostgreSQL для Apache Superset."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text


TABLE_COLUMNS = {
    "customer_segments": [
        "user_id",
        "segment_id",
        "segment_name",
        "monthly_spend",
        "transaction_count",
        "average_check",
        "income_rub_year",
        "top_category_id",
        "online_share",
        "refund_share",
        "cashback_response",
    ],
    "segment_profiles": [
        "segment_id",
        "segment_name",
        "users_count",
        "avg_age",
        "avg_income",
        "avg_monthly_spend",
        "avg_transaction_count",
        "avg_check",
        "favorite_categories",
        "online_share",
        "previous_cashback_response",
    ],
    "uplift_predictions": [
        "segment_id",
        "category_id",
        "category_name",
        "rate_pct",
        "users_count",
        "baseline_spend",
        "expected_spend",
        "uplift_rub",
        "uplift_pct",
        "cashback_cost",
        "category_margin",
        "expected_revenue",
        "expected_profit",
        "confidence",
    ],
    "selected_offers": [
        "segment_id",
        "segment_name",
        "category_id",
        "category_name",
        "rate_pct",
        "users_count",
        "baseline_spend",
        "expected_uplift_rub",
        "expected_uplift_pct",
        "budget_cost",
        "expected_profit",
    ],
    "summary_metrics": [
        "snapshot_id",
        "users_total",
        "users_with_offers",
        "segments_count",
        "budget_limit",
        "budget_used",
        "budget_used_pct",
        "expected_uplift_rub",
        "expected_profit",
    ],
}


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


def validate_columns(table: str, frame: pd.DataFrame) -> pd.DataFrame:
    required = TABLE_COLUMNS[table]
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
        table: validate_columns(
            table,
            read_summary(artifacts_dir)
            if table == "summary_metrics"
            else read_table(artifacts_dir, table),
        )
        for table in TABLE_COLUMNS
    }

    engine = create_engine(database_url, pool_pre_ping=True)
    with engine.begin() as connection:
        connection.execute(text("CREATE SCHEMA IF NOT EXISTS dashboard"))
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

