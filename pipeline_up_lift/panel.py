"""Prepare the assignment panel from the raw Parquet tables with Polars."""
import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import polars as pl


PAIR = ["user_id", "category_id"]
KEY = ["user_id", "month", "category_id"]


def monthly_ledger(data: Path) -> pl.DataFrame:
    # Keep integer kopecks in the aggregation for reproducible monetary totals.
    ledger = (
        pl.scan_parquet(data / "transactions.parquet")
        .select("user_id", "category_id", "ts", "error", "amount_rub", "cashback_rub")
        .with_columns(
            pl.col("ts").str.to_datetime("%Y-%m-%d %H:%M").alias("date"),
            pl.col("error").fill_null("").str.strip_chars().eq("").alias("success"),
            (pl.col("amount_rub") * 100).round().cast(pl.Int64).alias("amount"),
            (pl.col("cashback_rub") * 100).round().cast(pl.Int64).alias("cashback"),
        )
        .with_columns(
            pl.col("date").dt.year().alias("year"),
            pl.col("date").dt.month().cast(pl.Int64).alias("month"),
        )
        .filter((pl.col("year") == 2024) | ((pl.col("year") == 2025) & (pl.col("month") <= 9)))
    )
    success = pl.col("success")
    amount = pl.col("amount")
    return (
        ledger.group_by("year", *KEY)
        .agg(
            amount.filter(success & (amount > 0)).sum().alias("gross"),
            (-amount.filter(success & (amount < 0)).sum()).alias("refund"),
            (success & (amount > 0)).sum().alias("purchase_count"),
            # Payouts are a signed ledger field. Even some error-labelled rows paid cashback.
            pl.col("cashback").sum().alias("cashback"),
        )
        .collect()
    )


def prepare(data: Path) -> pl.DataFrame:
    users = pl.read_parquet(data / "users.parquet", columns=["user_id"])
    categories = pl.read_parquet(data / "categories.parquet", columns=["category_id", "eligible"])
    categories = categories.filter(pl.col("eligible") == 1).select("category_id")
    pairs = users.join(categories, how="cross")
    if pairs.n_unique(PAIR) != pairs.height or any(pairs.null_count().row(0)):
        raise ValueError("Missing or duplicate keys in users/categories")

    ledger = monthly_ledger(data)
    history = ledger.filter(pl.col("year") == 2024)
    # The share denominator includes spending in ineligible categories as well.
    totals = history.group_by("user_id").agg(pl.col("gross").sum().alias("user_gross"))
    features = history.group_by(PAIR).agg(
        pl.col("gross").sum().alias("pair_gross"),
        (pl.col("purchase_count").sum() / 12).alias("base_count"),
        (pl.col("purchase_count") > 0).sum().alias("active_months"),
        *[
            (pl.col("gross").filter(pl.col("month") == month).sum() / 100)
            .alias(f"season_spend_{month:02d}")
            for month in range(1, 13)
        ],
    )
    features = (
        pairs.join(totals, on="user_id", how="left", validate="m:1")
        .join(features, on=PAIR, how="left", validate="1:1")
        .fill_null(0)
        .with_columns(
            (pl.col("pair_gross") / 1200).alias("base_spend"),
            pl.when(pl.col("user_gross") > 0)
            .then(pl.col("pair_gross") / pl.col("user_gross"))
            .otherwise(0.0).alias("category_share"),
            (pl.col("pair_gross") == 0).cast(pl.Int8).alias("no_history"),
            (pl.col("user_gross") == 0).cast(pl.Int8).alias("no_user_history"),
        )
        .drop("pair_gross", "user_gross")
    )
    offers = (
        pl.read_parquet(data / "offers_log.parquet", columns=[*KEY, "rate_pct"])
        .filter(pl.col("month").is_in([f"2025-{m:02d}" for m in range(1, 10)]))
        .with_columns(pl.col("month").str.slice(5, 2).cast(pl.Int64))
    )
    if any(offers.null_count().row(0)) or offers.filter(pl.col("rate_pct") <= 0).height:
        raise ValueError("Invalid assignment key or rate")
    outcomes = ledger.filter(pl.col("year") == 2025).select(
        *KEY, "purchase_count",
        (pl.col("gross") / 100).alias("gross_spend"),
        (pl.col("refund") / 100).alias("refunds"),
        ((pl.col("gross") - pl.col("refund")) / 100).alias("net_spend"),
        (pl.col("cashback") / 100).alias("cashback_rub"),
    )
    panel = (
        features.join(pl.DataFrame({"month": range(1, 10)}), how="cross")
        .join(offers, on=KEY, how="left", validate="1:1")
        .join(outcomes, on=KEY, how="left", validate="1:1")
        .fill_null(0)
        .with_columns(
            ((pl.col("rate_pct") > 0).cast(pl.Int64).sum().over("user_id", "month")
             - (pl.col("rate_pct") > 0).cast(pl.Int64)).alias("other_offers")
        )
        .sort(KEY)
    )
    if panel.filter(pl.col("rate_pct") > 0).height != offers.height:
        raise ValueError("Assignments lost when joining to the eligible user × month × category grid")
    return panel


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    panel = prepare(args.data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, suffix=".parquet", delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        panel.write_parquet(staged)
        staged.replace(args.output)
    finally:
        staged.unlink(missing_ok=True)
    assigned = panel.filter(pl.col("rate_pct") > 0)
    print(f"Panel rows={panel.height}, assignments={assigned.height}, "
          f"assigned without purchases={assigned.filter(pl.col('purchase_count') == 0).height}")


if __name__ == "__main__":
    main()
