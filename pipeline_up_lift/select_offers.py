"""Select a single quarterly cashback package per segment under a shared budget."""

import argparse
from fcntl import LOCK_EX, flock
import json
from fractions import Fraction
from math import fsum
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_array

if __package__:
    from .check import RATES, keys_match, require
else:
    from check import RATES, keys_match, require


CASE_RULES = {
    "max_categories_per_client_month": 3,
    "rate_grid_pct": RATES,
    "only_eligible_categories": True,
    "rate_must_not_exceed_category_r_max": True,
    "budget_share_of_organic_spend": 0.0025,
    "evaluation_horizon_months": 3,
    "offer_applies_to_all_horizon_months": True,
}
PAIR = ["segment_id", "category_id"]
KEY = [*PAIR, "rate_pct"]
SUBMISSION_COLUMNS = ["user_id", "category_id", "rate_pct"]
SELECTED_COLUMNS = [
    "segment_id", "segment_name", "category_id", "category_name", "rate_pct",
    "users_count", "baseline_spend", "expected_uplift_rub", "expected_uplift_pct",
    "budget_cost", "expected_profit",
]


def load_cohorts(data: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    users = pl.read_parquet(data / "users.parquet", columns=["user_id"])
    source = pl.scan_parquet(data / "clients_segments.parquet")
    name = pl.col("label") if "label" in source.collect_schema() else pl.lit(None, dtype=pl.String)
    cohorts = source.select(
        "user_id",
        pl.col("segment").alias("segment_id"),
        name.fill_null(pl.format("Сегмент {}", pl.col("segment"))).alias("segment_name"),
    ).collect()
    require(cohorts["segment_id"].null_count() == 0, "Missing segment labels")
    keys_match(cohorts, users, ["user_id"])
    profiles = cohorts.group_by("segment_id").agg(
        pl.col("segment_name").first(),
        pl.col("segment_name").n_unique().alias("name_count"),
        pl.len().cast(pl.Int64).alias("cohort_size"),
    )
    require((profiles["name_count"] == 1).all(), "Inconsistent names within a segment")
    return cohorts.select("user_id", "segment_id"), profiles.drop("name_count")


def annual_spend(
    data: Path, cohorts: pl.DataFrame, eligible: pl.DataFrame,
) -> tuple[pl.DataFrame, int]:
    # The nominal budget and the submission validator count positive amounts
    # regardless of the transaction error flag. Aggregate exact kopecks.
    ledger = (
        pl.scan_parquet(data / "transactions.parquet")
        .select("user_id", "category_id", pl.col("ts").cast(pl.String), "amount_rub")
        .filter(
            (pl.col("ts") >= "2024-01-01")
            & (pl.col("ts") < "2025-01-01")
            & (pl.col("amount_rub") > 0)
        )
        .join(eligible.select("category_id").lazy(), on="category_id", how="semi")
        .with_columns((pl.col("amount_rub") * 100).alias("kopecks"))
        .group_by("user_id", "category_id")
        .agg(
            pl.col("kopecks").round().cast(pl.Int64).sum().alias("annual_kopecks"),
            ((pl.col("kopecks") - pl.col("kopecks").round()).abs() <= 1e-6)
            .all().alias("valid_kopecks"),
        )
        .collect()
        .join(cohorts, on="user_id", how="left", validate="m:1")
    )
    require(ledger["valid_kopecks"].all(), "Baseline amounts must be in whole kopecks")
    require(ledger["segment_id"].null_count() == 0, "Baseline contains users missing from cohorts")
    by_segment = ledger.group_by(PAIR).agg(pl.col("annual_kopecks").sum())
    return by_segment, int(ledger["annual_kopecks"].sum())


def optimize(
    candidates: pl.DataFrame, budget_units: int, max_categories: int, objective: str = "profit",
) -> tuple[pl.DataFrame, str]:
    if objective == "profit":
        value = pl.col("expected_profit")
    elif objective == "score":
        value = pl.col("category_margin") * pl.col("uplift_rub") - 0.7 * pl.col("cashback_cost")
    else:
        raise ValueError(f"Unknown objective: {objective}")

    candidates = candidates.with_columns(value.alias("objective_value"))
    require(candidates["objective_value"].is_finite().fill_null(False).all(),
            f"Every candidate must have a finite {objective} objective value")
    # All constraints are upper bounds. Dropping nonpositive offers preserves
    # the optimal value and leaves the slot empty when the objective cannot improve.
    candidates = candidates.filter(pl.col("objective_value") > 0)
    if candidates.is_empty():
        return candidates, "Optimal (no candidates with positive objective value)"

    size = candidates.height
    _, segments = np.unique(candidates["segment_id"].to_numpy(), return_inverse=True)
    _, pairs = np.unique(candidates.select(PAIR).to_numpy(), axis=0, return_inverse=True)
    segments = segments.ravel()
    pairs = pairs.ravel()
    segment_count = int(segments.max()) + 1
    pair_count = int(pairs.max()) + 1
    budget_row = segment_count + pair_count
    costs = candidates["cost_units"].to_numpy()
    matrix = coo_array(
        (
            np.concatenate((np.ones(2 * size), costs)),
            (
                np.concatenate((segments, segment_count + pairs, np.full(size, budget_row))),
                np.tile(np.arange(size), 3),
            ),
        ),
        shape=(budget_row + 1, size),
    ).tocsc()
    limits = np.concatenate((
        np.full(segment_count, max_categories), np.ones(pair_count), [budget_units],
    ))
    solution = milp(
        -candidates["objective_value"].to_numpy(),
        integrality=np.ones(size, dtype=np.uint8),
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(matrix, -np.inf, limits),
        options={"mip_rel_gap": 0.0},
    )
    require(solution.success and solution.status == 0 and solution.x is not None,
            f"MILP did not certify an optimum ({solution.status}): {solution.message}")
    rounded = np.rint(solution.x)
    require(np.isin(rounded, [0, 1]).all() and
            np.allclose(solution.x, rounded, rtol=0, atol=1e-6),
            "MILP returned non-binary decisions")
    selected = candidates.filter(pl.Series(rounded.astype(bool)))
    require(selected.select(PAIR).n_unique() == selected.height,
            "MILP selected several rates for a segment/category")
    require((selected.group_by("segment_id").len()["len"] <= max_categories).all(),
            "MILP exceeded the category limit")
    require(sum(selected["cost_units"]) <= budget_units,
            "MILP solution exceeds the exact budget after rounding binary decisions")
    return selected, f"Optimal (HiGHS status {solution.status}, MIP gap {solution.mip_gap:g})"


def select_offers(data: Path, artifacts: Path, objective: str = "profit") -> float:
    """Write the selection and submission, then return the nominal budget limit in rubles."""
    rules_path = data / "offer_rules.json"
    if rules_path.is_file():
        rules = json.loads(rules_path.read_text(encoding="utf-8"))
        conflicts = [key for key, value in CASE_RULES.items() if rules.get(key) != value]
        if conflicts:
            print(f"Using case document rules for: {', '.join(conflicts)}", file=sys.stderr)

    cohorts, profiles = load_cohorts(data)
    categories = pl.read_parquet(data / "categories.parquet", columns=[
        "category_id", "eligible", "r_max_pct",
    ])
    require(categories["category_id"].null_count() == 0 and
            categories["category_id"].n_unique() == categories.height,
            "Missing or duplicate category IDs")
    eligible = categories.filter(pl.col("eligible") == 1).select("category_id", "r_max_pct")
    require(eligible["r_max_pct"].null_count() == 0, "Missing rate caps for eligible categories")

    candidates = pl.read_parquet(artifacts / "uplift_predictions.parquet")
    require(not any(candidates.select(KEY).null_count().row(0)) and
            candidates.select(KEY).n_unique() == candidates.height,
            "Missing or duplicate candidate segment/category/rate keys")
    require(candidates["expected_profit"].is_finite().fill_null(False).all(),
            "Every candidate must have a finite expected_profit")
    candidates = (
        candidates.join(profiles, on="segment_id", how="left", validate="m:1")
        .join(eligible, on="category_id", how="left", validate="m:1")
        .sort(KEY)
    )
    require((candidates["users_count"] == candidates["cohort_size"]).fill_null(False).all(),
            "Candidate segment or users_count does not match cohort membership")
    require(candidates.select(
        (pl.col("rate_pct").is_in(RATES) & (pl.col("rate_pct") <= pl.col("r_max_pct")))
        .fill_null(False).all()
    ).item(), "Candidate uses an ineligible category or an invalid rate")

    by_segment, total_kopecks = annual_spend(data, cohorts, eligible)
    # One integer cost unit is one annual kopeck times one rate percentage point.
    # The quarter/12 conversion cancels on both sides of the solver constraint.
    unit_rub = Fraction(CASE_RULES["evaluation_horizon_months"], 12 * 100 * 100)
    limit_units = total_kopecks * Fraction(str(CASE_RULES["budget_share_of_organic_spend"])) * 100
    candidates = candidates.join(by_segment, on=PAIR, how="left", validate="m:1").with_columns(
        pl.col("rate_pct").cast(pl.Int64),
        (pl.col("annual_kopecks").fill_null(0) * pl.col("rate_pct").cast(pl.Int64)).alias("cost_units"),
    )
    selected, status = optimize(
        candidates, int(limit_units), CASE_RULES["max_categories_per_client_month"], objective,
    )
    submission = (
        cohorts.join(selected.select(KEY), on="segment_id", how="inner")
        .select(SUBMISSION_COLUMNS).sort("user_id", "category_id")
    )
    output = selected.with_columns(
        pl.col("uplift_rub").alias("expected_uplift_rub"),
        pl.col("uplift_pct").alias("expected_uplift_pct"),
        (pl.col("cost_units") * unit_rub.numerator / unit_rub.denominator).alias("budget_cost"),
    ).select(SELECTED_COLUMNS).sort(PAIR)

    with TemporaryDirectory(dir=artifacts) as temporary:
        staged = Path(temporary)
        output.write_parquet(staged / "selected_offers.parquet")
        submission.write_csv(staged / "submission.csv", separator=";")
        # Serialize publication by concurrent runs using the same output directory.
        directory = os.open(artifacts, os.O_RDONLY | os.O_DIRECTORY)
        try:
            flock(directory, LOCK_EX)
            destinations = [artifacts / "selected_offers.parquet", artifacts / "submission.csv"]
            require(not any(path.is_dir() for path in destinations), "An output path is a directory")
            for path in destinations:
                (staged / path.name).replace(path)
        finally:
            os.close(directory)

    used_units = sum(selected["cost_units"])
    share = 100 * used_units / limit_units if limit_units else 0.0
    print(f"Objective: {objective}")
    print(f"Solver: {status}")
    print(f"Selected offers: {output.height} across {selected['segment_id'].n_unique()} segments")
    print(f"Clients reached: {submission['user_id'].n_unique()}/{cohorts.height} "
          f"({submission.height} submission rows)")
    print(f"Nominal budget: {float(used_units * unit_rub):,.6f} / "
          f"{float(limit_units * unit_rub):,.6f} RUB ({float(share):.4f}%)")
    print(f"Expected profit: {fsum(output['expected_profit']):,.6f} RUB")
    if objective == "score":
        print(f"Expected Score: {fsum(selected['objective_value']):,.6f} RUB")
    confidence = selected["confidence"].drop_nulls()
    confidence = confidence.filter(confidence.is_finite())
    if len(confidence):
        print(f"Selected confidence range: {confidence.min():.4f}–{confidence.max():.4f}")
    return float(limit_units * unit_rub)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root / "data",
                        help=f"Input Parquet and optional offer_rules.json (default: {root / 'data'})")
    parser.add_argument("--artifacts", type=Path, default=root / "artifacts",
                        help=f"Predictions and output files (default: {root / 'artifacts'})")
    parser.add_argument("--objective", choices=("profit", "score"), default="profit",
                        help="Maximize expected net profit (default), or maximize category margin "
                             "times uplift minus 0.7 times predicted cashback")
    args = parser.parse_args()
    select_offers(args.data, args.artifacts, args.objective)


if __name__ == "__main__":
    main()
