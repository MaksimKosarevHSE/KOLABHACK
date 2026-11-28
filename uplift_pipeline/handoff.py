"""Prepare segment assignments and raw Parquet for uplift estimation."""

from pathlib import Path

import polars as pl

from uplift_pipeline.check import keys_match, require


RAW_INPUTS = ("users.parquet", "transactions.parquet", "categories.parquet", "offers_log.parquet")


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
