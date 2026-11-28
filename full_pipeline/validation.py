"""Validate dashboard artifacts against source data and business rules."""

import json
from math import fsum, isclose
from pathlib import Path


def validate_artifacts(data: Path, artifacts: Path, *, require_submission: bool = True) -> None:
    import polars as pl

    from full_pipeline.artifacts import CUSTOMER_COLUMNS, PROFILE_COLUMNS
    from uplift_pipeline.check import KEY, RATES, keys_match, require, verify_predictions
    from uplift_pipeline.select_offers import CASE_RULES, SELECTED_COLUMNS, SUBMISSION_COLUMNS

    customers = pl.read_parquet(artifacts / "customer_segments.parquet")
    profiles = pl.read_parquet(artifacts / "segment_profiles.parquet")
    predictions = pl.read_parquet(artifacts / "uplift_predictions.parquet")
    offers = pl.read_parquet(artifacts / "selected_offers.parquet")
    summary = json.loads((artifacts / "summary_metrics.json").read_text(encoding="utf-8"))
    for filename, table, columns in (
        ("customer_segments.parquet", customers, CUSTOMER_COLUMNS),
        ("segment_profiles.parquet", profiles, PROFILE_COLUMNS),
        ("selected_offers.parquet", offers, SELECTED_COLUMNS),
    ):
        require(table.columns == columns, f"{filename} has an incorrect schema")
    users = pl.read_parquet(data / "users.parquet", columns=["user_id"])
    keys_match(customers, users, ["user_id"])
    require(not any(customers.select("segment_id", "segment_name").null_count().row(0)),
            "Missing segment IDs or names")
    actual_profiles = customers.group_by("segment_id").agg(
        pl.len().alias("users_count"),
        pl.col("segment_name").first(),
        pl.col("segment_name").n_unique().alias("names"),
        pl.col("cashback_response").mean().alias("previous_cashback_response"),
    )
    keys_match(profiles, actual_profiles, ["segment_id"])
    require((actual_profiles["names"] == 1).all(), "Inconsistent segment names")
    for row, actual in zip(profiles.sort("segment_id").to_dicts(),
                           actual_profiles.sort("segment_id").to_dicts(), strict=True):
        for field in ("segment_name", "users_count"):
            require(row[field] == actual[field], f"segment_profiles.parquet has an incorrect {field}")
        recorded, calculated = row["previous_cashback_response"], actual["previous_cashback_response"]
        require((recorded is None and calculated is None) or
                (recorded is not None and calculated is not None
                 and isclose(recorded, calculated, rel_tol=1e-9, abs_tol=1e-12)),
                "segment_profiles.parquet has an incorrect previous_cashback_response")

    categories = pl.read_parquet(data / "categories.parquet").filter(pl.col("eligible") == 1)
    verify_predictions(predictions, customers.select("user_id", "segment_id"), categories)
    limit = CASE_RULES["max_categories_per_client_month"]
    require(offers.select(KEY[:2]).n_unique() == offers.height, "Multiple rates for a segment/category")
    require((offers.group_by("segment_id").len()["len"] <= limit).all(), "Too many offers per segment")
    references = predictions.select(
        *KEY, "category_name", "users_count", "baseline_spend", "expected_profit",
        pl.col("uplift_rub").alias("expected_uplift_rub"), pl.col("uplift_pct").alias("expected_uplift_pct"),
    ).join(profiles.select("segment_id", "segment_name"), on="segment_id", validate="m:1")
    expected = references.join(offers.select(KEY), on=KEY, how="semi")
    reference_columns = expected.columns
    require(offers.select(reference_columns).sort(KEY).equals(expected.sort(KEY)),
            "Selected offers disagree with category, profile, or uplift predictions")

    expected_submission = (
        customers.join(offers.select(KEY), on="segment_id", how="inner").select(SUBMISSION_COLUMNS)
    )
    submission = expected_submission
    if require_submission:
        submission = pl.read_csv(
            artifacts / "submission.csv", separator=";",
            schema_overrides={column: pl.Int64 for column in SUBMISSION_COLUMNS},
        )
        require(submission.columns == SUBMISSION_COLUMNS, "submission.csv has an incorrect schema")
        keys_match(submission, expected_submission, SUBMISSION_COLUMNS)
    require(submission.select("user_id", "category_id").n_unique() == submission.height,
            "Duplicate user/category pairs in submission")
    require(submission["rate_pct"].is_in(RATES).all(), "Invalid cashback rate")


    purchases = (
        pl.scan_parquet(data / "transactions.parquet")
        .join(categories.select("category_id").lazy(), on="category_id", how="semi")
        .filter(
            pl.col("ts").cast(pl.String).str.starts_with("2024-"),
            pl.col("amount_rub") > 0,
        )
        .group_by("user_id", "category_id")
        .agg((pl.col("amount_rub").sum() * 100).round().cast(pl.Int64).alias("annual_kopecks"))
        .collect()
    )
    client_costs = (
        submission.join(purchases, on=["user_id", "category_id"], how="left", validate="1:1")
        .join(customers.select("user_id", "segment_id"), on="user_id", validate="m:1")
        .group_by(KEY)
        .agg((pl.col("annual_kopecks").fill_null(0) * pl.col("rate_pct")).sum().alias("cost_units"))
    )
    keys_match(client_costs, offers, KEY)
    quarter = CASE_RULES["evaluation_horizon_months"] / 12
    cost_unit_rub = quarter / 10000
    annual_rub = purchases["annual_kopecks"].sum() / 100
    budget_limit = CASE_RULES["budget_share_of_organic_spend"] * annual_rub * quarter
    budget_used = client_costs["cost_units"].sum() * cost_unit_rub
    require(budget_used <= budget_limit + 1e-9, "Submission exceeds the nominal budget")
    for cost, ledger_cost in zip(offers.sort(KEY)["budget_cost"],
                                 client_costs.sort(KEY)["cost_units"], strict=True):
        require(isclose(cost, ledger_cost * cost_unit_rub, rel_tol=0, abs_tol=1e-8),
                "Segment offer cost differs from client submission")

    expected_summary = {
        "users_total": customers.height,
        "users_with_offers": submission["user_id"].n_unique(),
        "segments_count": profiles.height,
        "budget_limit": budget_limit,
        "budget_used": budget_used,
        "budget_used_pct": 100 * budget_used / budget_limit if budget_limit else 0,
        "expected_uplift_rub": fsum(offers["expected_uplift_rub"]),
        "expected_profit": fsum(offers["expected_profit"]),
    }
    require(summary.keys() == expected_summary.keys(), "summary_metrics.json has unexpected fields")
    for key, value in expected_summary.items():
        require(isclose(summary[key], value, rel_tol=1e-10, abs_tol=1e-8),
                f"summary_metrics.json has an incorrect {key}")
    print(f"Validated {customers.height} customers, {profiles.height} segments, {predictions.height} "
          f"predictions, {offers.height} offers and {submission.height} submission rows.", flush=True)
