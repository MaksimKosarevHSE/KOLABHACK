"""Assemble the dashboard files in README.md and the client submission."""

import argparse
from fcntl import LOCK_EX, flock
import json
from math import fsum
import os
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import polars as pl

from pipeline_up_lift.check import keys_match, require, verify_predictions
from pipeline_up_lift.panel import prepare
from pipeline_up_lift.select_offers import select_offers


ROOT = Path(__file__).resolve().parent
RAW_INPUTS = ("users.parquet", "transactions.parquet", "categories.parquet", "offers_log.parquet")
CUSTOMER_COLUMNS = [
    "user_id", "segment_id", "segment_name", "monthly_spend", "transaction_count",
    "average_check", "income_rub_year", "top_category_id", "online_share", "refund_share",
    "cashback_response",
]
PROFILE_COLUMNS = [
    "segment_id", "segment_name", "users_count", "avg_age", "avg_income", "avg_monthly_spend",
    "avg_transaction_count", "avg_check", "favorite_categories", "online_share",
    "previous_cashback_response",
]
FINAL_FILES = (
    "customer_segments.parquet", "segment_profiles.parquet", "uplift_predictions.parquet",
    "selected_offers.parquet", "summary_metrics.json", "submission.csv",
)
UPLIFT_REPORTS = ("uplift_validation.csv", "uplift_validation.json")


def prepare_inputs(data: Path, segmentation_run: Path, destination: Path) -> None:
    """Expose raw inputs and the current segment assignments to existing uplift tools."""
    destination.mkdir(parents=True)
    for name in RAW_INPUTS:
        path = data / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing raw input: {path}")
        (destination / name).symlink_to(path.resolve())
    rules = data / "offer_rules.json"
    if rules.is_file():
        (destination / rules.name).symlink_to(rules.resolve())

    customers = pl.read_parquet(segmentation_run / "customer_segments.parquet",
                                columns=["user_id", "segment_id", "segment_name"])
    users = pl.read_parquet(data / "users.parquet", columns=["user_id"])
    keys_match(customers, users, ["user_id"])
    require(customers["segment_id"].null_count() == 0, "Missing customer segment IDs")
    customers.rename({"segment_id": "segment", "segment_name": "label"}).write_parquet(
        destination / "clients_segments.parquet"
    )


def historical_response(data: Path) -> pl.DataFrame:
    """Mean excess frequency of above-baseline spending on previous assignments."""
    month_category = ["month", "category_id"]
    activity = prepare(data).select(
        "user_id", *month_category, "rate_pct",
        (pl.col("gross_spend") > pl.coalesce([
            pl.when(pl.col("month") == month).then(pl.col(f"season_spend_{month:02d}"))
            for month in range(1, 10)
        ])).cast(pl.Float64).alias("above_baseline"),
    )
    controls = activity.filter(pl.col("rate_pct") == 0).group_by(month_category).agg(
        pl.col("above_baseline").mean().alias("control_frequency")
    )
    return (
        activity.filter(pl.col("rate_pct") > 0)
        .join(controls, on=month_category, how="left", validate="m:1")
        .group_by("user_id")
        .agg((pl.col("above_baseline") - pl.col("control_frequency")).mean().alias("cashback_response"))
    )


def build_profiles(data: Path, segmentation_run: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    customers = (
        pl.read_parquet(segmentation_run / "customer_segments.parquet", columns=CUSTOMER_COLUMNS[:-1])
        .join(historical_response(data), on="user_id", how="left", validate="1:1")
        .select(CUSTOMER_COLUMNS).sort("user_id")
    )
    aggregates = customers.group_by("segment_id").agg(
        pl.len().alias("actual_count"),
        pl.col("segment_name").first().alias("actual_name"),
        pl.col("segment_name").n_unique().alias("name_count"),
        pl.col("cashback_response").mean().alias("previous_cashback_response"),
    )
    profiles = pl.read_parquet(segmentation_run / "segment_profiles.parquet", columns=PROFILE_COLUMNS[:-1])
    keys_match(profiles, aggregates, ["segment_id"])
    profiles = profiles.join(aggregates, on="segment_id", validate="1:1").sort("segment_id")
    require(profiles.select(
        ((pl.col("users_count") == pl.col("actual_count"))
         & (pl.col("segment_name") == pl.col("actual_name"))
         & (pl.col("name_count") == 1)).fill_null(False).all()
    ).item(), "Segmentation profiles disagree with customer assignments")
    return customers, profiles.select(PROFILE_COLUMNS)


def publish_artifacts(source: Path, destination: Path) -> None:
    files = (*FINAL_FILES, *(name for name in UPLIFT_REPORTS if (source / name).is_file()))
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination, prefix=".publish-") as temporary:
        staged = Path(temporary)
        for name in files:
            copyfile(source / name, staged / name)
        directory = os.open(destination, os.O_RDONLY | os.O_DIRECTORY)
        try:
            flock(directory, LOCK_EX)
            require(not any((destination / name).is_dir() for name in files), "An output path is a directory")
            for name in files:
                (staged / name).replace(destination / name)
        finally:
            os.close(directory)


def build(data: Path, segmentation_run: Path, uplift_dir: Path, artifacts: Path, objective: str) -> None:
    with TemporaryDirectory(prefix="kolabhack-artifacts-") as temporary:
        work = Path(temporary)
        adapted = work / "data"
        prepare_inputs(data, segmentation_run, adapted)
        output = work / "artifacts"
        output.mkdir()

        print("Checking that uplift predictions match this segmentation and category catalog", flush=True)
        categories = pl.read_parquet(data / "categories.parquet").filter(pl.col("eligible") == 1)
        customers, profiles = build_profiles(data, segmentation_run)
        predictions_path = uplift_dir / "uplift_predictions.parquet"
        predictions = pl.read_parquet(predictions_path)
        verify_predictions(predictions, customers.select("user_id", "segment_id"), categories)
        copyfile(predictions_path, output / predictions_path.name)
        for name in UPLIFT_REPORTS:
            if (uplift_dir / name).is_file():
                copyfile(uplift_dir / name, output / name)

        print("Selecting offers and building dashboard tables", flush=True)
        budget_limit = select_offers(adapted, output, objective)
        selected = pl.read_parquet(output / "selected_offers.parquet")
        budget_used = fsum(selected["budget_cost"])
        served = customers.join(selected.select("segment_id"), on="segment_id", how="semi")
        summary = {
            "users_total": customers.height,
            "users_with_offers": served.height,
            "segments_count": profiles.height,
            "budget_limit": budget_limit,
            "budget_used": budget_used,
            "budget_used_pct": 100 * budget_used / budget_limit if budget_limit else 0.0,
            "expected_uplift_rub": fsum(selected["expected_uplift_rub"]),
            "expected_profit": fsum(selected["expected_profit"]),
        }
        customers.write_parquet(output / "customer_segments.parquet")
        profiles.write_parquet(output / "segment_profiles.parquet")
        (output / "summary_metrics.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
        publish_artifacts(output, artifacts)
        print(f"Published dashboard artifacts and submission in {artifacts}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--segmentation-run", type=Path, required=True)
    parser.add_argument("--uplift-dir", type=Path, required=True, help="Directory with uplift_predictions.parquet")
    parser.add_argument("--artifacts", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--objective", choices=("profit", "score"), default="profit")
    args = parser.parse_args()
    build(args.data, args.segmentation_run, args.uplift_dir, args.artifacts, args.objective)


if __name__ == "__main__":
    main()
