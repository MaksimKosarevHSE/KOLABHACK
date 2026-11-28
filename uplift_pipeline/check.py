"""Independently reconcile the on-disk training panel and dashboard candidates."""
import argparse
from pathlib import Path

import numpy as np
import polars as pl

OBS = ["user_id", "month", "category_id"]
KEY = ["segment_id", "category_id", "rate_pct"]
OUTPUT = [
    "segment_id", "category_id", "category_name", "rate_pct", "users_count",
    "baseline_spend", "expected_spend", "uplift_rub", "uplift_pct", "cashback_cost",
    "category_margin", "expected_revenue", "expected_profit", "confidence",
]
RATES = [1, 2, 3, 5, 7, 10]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def keys_match(actual, expected, keys):
    """Equal row counts, unique keys and no missing reference keys imply equality."""
    require(actual.height == expected.height, f"Wrong row count for {keys}")
    require(actual.select(keys).n_unique() == actual.height, f"Duplicate {keys}")
    require(expected.select(keys).n_unique() == expected.height, f"Duplicate reference {keys}")
    require(expected.select(keys).join(actual.select(keys), on=keys, how="anti").is_empty(),
            f"Missing reference keys {keys}")


def close(actual, expected, description):
    require(np.allclose(actual, expected, rtol=1e-10, atol=1e-7), f"Mismatch in {description}")


def verify_panel(data, panel, users, categories):
    require("segment" not in panel.columns and "segment_id" not in panel.columns,
            "Cohorts leaked into training panel")
    months = pl.DataFrame({"month": list(range(1, 10))})
    grid = users.join(months, how="cross").join(categories.select("category_id"), how="cross")
    keys_match(panel, grid, OBS)
    offers = pl.read_parquet(data / "offers_log.parquet").filter(
        pl.col("month").is_between(pl.lit("2025-01"), pl.lit("2025-09"))
    ).with_columns(
        pl.col("month").str.to_date("%Y-%m").dt.month().cast(pl.Int64)
    )
    keys_match(panel.filter(pl.col("rate_pct") > 0), offers, OBS + ["rate_pct"])
    require(panel.filter(~pl.col("rate_pct").is_in([0] + RATES) | pl.col("rate_pct").is_null()).is_empty(),
            "Unexpected training rate")
    tx = pl.scan_parquet(data / "transactions.parquet").filter(
        pl.col("ts").str.slice(0, 7).is_between(pl.lit("2025-01"), pl.lit("2025-09")),
    ).with_columns(pl.col("ts").str.slice(5, 2).cast(pl.Int64).alias("month"))
    success = pl.col("error").fill_null("").str.strip_chars() == ""
    amt = pl.when(success).then(pl.col("amount_rub")).otherwise(0)
    observed = tx.group_by(OBS).agg(
        amt.clip(lower_bound=0).sum().alias("gross_spend"),
        (-amt.clip(upper_bound=0)).sum().alias("refunds"),
        amt.sum().alias("net_spend"),
        (amt > 0).sum().alias("purchase_count"),
        pl.col("cashback_rub").sum(),
    ).collect()
    sorted_panel = panel.sort(OBS)
    reference = grid.join(observed, on=OBS, how="left").fill_null(0).sort(OBS)
    for field in ["gross_spend", "refunds", "net_spend", "purchase_count", "cashback_rub"]:
        close(sorted_panel[field], reference[field], field)
    other_expected = ((pl.col("rate_pct") > 0).sum().over(["user_id", "month"])
                      - (pl.col("rate_pct") > 0).cast(pl.Int64))
    close(panel["other_offers"], panel.select(other_expected).to_series(), "other_offers")
    no_purchases = panel.filter((pl.col("rate_pct") > 0) & (pl.col("purchase_count") == 0))
    print(f"Panel: {panel.height} unique observations, {offers.height} assignments, "
          f"{no_purchases.height} assignments with no successful positive purchase.")


def verify_history(data, panel):
    pair = ["user_id", "category_id"]
    months = [f"season_spend_{m:02d}" for m in range(1, 13)]
    fields = ["base_count", "base_spend", "category_share", "active_months",
              "no_history", "no_user_history", *months]
    observed = panel.select(*pair, *fields).unique().sort(pair)
    require(observed.height == panel.select(pair).n_unique(), "History changes during 2025")
    history = pl.scan_parquet(data / "transactions.parquet").filter(
        pl.col("ts").str.starts_with("2024-"),
        pl.col("error").fill_null("").str.strip_chars() == "",
        pl.col("amount_rub") > 0,
    ).select(*pair, pl.col("ts").str.slice(5, 2).cast(pl.Int8).alias("month"), "amount_rub").collect()
    gross = pl.col("amount_rub")
    hist_pairs = history.group_by(pair).agg(
        (gross.sum() / 12).alias("base_spend"), (pl.len() / 12).alias("base_count"),
        pl.col("month").n_unique().alias("active_months"),
        *[gross.filter(pl.col("month") == m).sum().alias(months[m - 1]) for m in range(1, 13)],
    )
    totals = history.group_by("user_id").agg(gross.sum().alias("user_total"))
    reference = observed.select(pair).join(hist_pairs, on=pair, how="left").join(
        totals, on="user_id", how="left"
    ).fill_null(0).with_columns(
        (pl.col("base_spend") == 0).alias("no_history"),
        (pl.col("user_total") == 0).alias("no_user_history"),
        pl.when(pl.col("user_total") > 0).then(12 * pl.col("base_spend") / pl.col("user_total"))
        .otherwise(0.0).alias("category_share"),
    ).sort(pair)
    for field in fields:
        close(observed[field], reference[field], f"2024 feature {field}")


def verify_predictions(result, cohorts, categories):
    require(result.columns == OUTPUT, "Expected exactly the README columns in order")
    for field in OUTPUT:
        if field == "category_name":
            require(result.schema[field] == pl.String, "Invalid category name type")
        else:
            require(result.schema[field].is_numeric(), f"Non-numeric {field}")
            values = result[field].drop_nulls()
            require(values.is_finite().all(), f"Non-finite {field}")
        if field != "uplift_pct":
            require(result[field].null_count() == 0, f"Missing {field}")
    sizes = cohorts.group_by("segment_id").len(name="users_count")
    candidates = categories.join(pl.DataFrame({"rate_pct": RATES}), how="cross").filter(
        pl.col("rate_pct") <= pl.col("r_max_pct")
    )
    ref = sizes.join(candidates, how="cross").sort(KEY)
    result = result.sort(KEY)
    keys_match(result, ref, KEY)
    require(result["category_name"].to_list() == ref["name"].to_list(), "Wrong category name")
    close(result["users_count"], ref["users_count"], "cohort population")
    close(result["category_margin"], ref["m_c"], "category margin")
    require(result.group_by(KEY[:2]).agg(pl.col("baseline_spend").n_unique().alias("n"))
            .filter(pl.col("n") != 1).is_empty(), "Different control for different rates")
    close(result["uplift_rub"], result["expected_spend"] - result["baseline_spend"], "uplift")
    require((result["uplift_pct"].is_null() == (result["baseline_spend"] == 0)).all(),
            "Invalid uplift_pct null mask")
    nz = result.filter(pl.col("baseline_spend") != 0)
    close(nz["uplift_pct"], 100 * nz["uplift_rub"] / nz["baseline_spend"], "uplift percent")
    close(result["expected_revenue"], result["uplift_rub"] * result["category_margin"], "revenue")
    close(result["expected_profit"], result["expected_revenue"] - result["cashback_cost"], "profit")
    require(result["confidence"].is_between(0, 1).all(), "Confidence outside [0, 1]")
    print(f"Predictions: {result.height} x {result.width}, {sizes.height} cohorts, "
          f"{candidates.height} legal category/rate pairs, "
          f"{(result['uplift_rub'] < 0).sum()} negative uplifts, "
          f"{(result['expected_profit'] < 0).sum()} negative profits.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    args = parser.parse_args()
    users = pl.read_parquet(args.data / "users.parquet", columns=["user_id"])
    cohorts = pl.read_parquet(args.data / "clients_segments.parquet", columns=["user_id", "segment"]
                             ).rename({"segment": "segment_id"})
    require(cohorts["segment_id"].null_count() == 0, "Missing segment label")
    keys_match(cohorts, users, ["user_id"])
    cats = pl.read_parquet(args.data / "categories.parquet").filter(pl.col("eligible") == 1)
    panel = pl.read_parquet(args.panel)
    verify_panel(args.data, panel, users, cats)
    verify_history(args.data, panel)
    verify_predictions(pl.read_parquet(args.predictions), cohorts, cats)


if __name__ == "__main__":
    main()
