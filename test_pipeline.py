"""Run the cashback pipeline end to end and report the first failing stage."""

import argparse
from contextlib import contextmanager
import json
from math import fsum, isclose
import os
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp
from time import perf_counter


ROOT = Path(__file__).resolve().parent


@contextmanager
def stage(name: str):
    start = perf_counter()
    print(f"[RUN] {name}", flush=True)
    try:
        yield
    except Exception as exc:
        print(f"[FAIL] {name}: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(1) from exc
    print(f"[PASS] {name} ({perf_counter() - start:.1f}s)", flush=True)


def command(log: Path, *args: object, env: dict[str, str]) -> None:
    invocation = [sys.executable, "-B", *map(str, args)]
    with log.open("w", encoding="utf-8") as stream:
        stream.write(f"Command: {invocation!r}\n")
        stream.flush()
        result = subprocess.run(invocation, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        tail = "\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-25:])
        print(tail, file=sys.stderr)
        raise RuntimeError(f"exit code {result.returncode}, log: {log}")


def validate_artifacts(data: Path, artifacts: Path) -> None:
    import polars as pl

    from build_artifacts import CUSTOMER_COLUMNS, PROFILE_COLUMNS
    from pipeline_up_lift.check import KEY, RATES, keys_match, require, verify_predictions
    from pipeline_up_lift.select_offers import CASE_RULES, SELECTED_COLUMNS, SUBMISSION_COLUMNS

    customers = pl.read_parquet(artifacts / "customer_segments.parquet")
    profiles = pl.read_parquet(artifacts / "segment_profiles.parquet")
    predictions = pl.read_parquet(artifacts / "uplift_predictions.parquet")
    offers = pl.read_parquet(artifacts / "selected_offers.parquet")
    summary = json.loads((artifacts / "summary_metrics.json").read_text(encoding="utf-8"))
    submission = pl.read_csv(artifacts / "submission.csv", separator=";",
                             schema_overrides={column: pl.Int64 for column in SUBMISSION_COLUMNS})
    for filename, table, columns in (
        ("customer_segments.parquet", customers, CUSTOMER_COLUMNS),
        ("segment_profiles.parquet", profiles, PROFILE_COLUMNS),
        ("selected_offers.parquet", offers, SELECTED_COLUMNS),
        ("submission.csv", submission, SUBMISSION_COLUMNS),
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
    keys_match(submission, expected_submission, SUBMISSION_COLUMNS)
    require(submission.select("user_id", "category_id").n_unique() == submission.height,
            "Duplicate user/category pairs in submission")
    require(submission["rate_pct"].is_in(RATES).all(), "Invalid cashback rate")

    # Independently calculate costs from the client CSV and the raw 2024 ledger.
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


def run(args: argparse.Namespace) -> None:
    with stage("inputs"):
        from build_artifacts import RAW_INPUTS, prepare_inputs, publish_artifacts

        for file in RAW_INPUTS:
            if not (args.data / file).is_file():
                raise FileNotFoundError(f"Missing {args.data / file}")
        args.runs_dir.mkdir(parents=True, exist_ok=True)
        job = Path(mkdtemp(prefix="e2e-", dir=args.runs_dir))
        print(f"Run directory and logs: {job}", flush=True)
        env = os.environ.copy()
        env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   POLARS_MAX_THREADS="2", PYTHONUNBUFFERED="1")
        env.setdefault("MPLCONFIGDIR", str(job / "matplotlib"))

    segment_root = job / "segmentation"
    with stage("segmentation"):
        command(job / "01-segmentation.log", "-m", "segmentation", "run",
                "--source", "raw", "--data-dir", args.data, "--output-root", segment_root, env=env)
        runs = list(segment_root.glob("*/run_metrics.json"))
        if len(runs) != 1:
            raise RuntimeError(f"Expected exactly one completed segmentation run in {segment_root}")
        segmentation_run = runs[0].parent

    adapted = job / "inputs"
    with stage("handoff from segmentation to uplift"):
        prepare_inputs(args.data, segmentation_run, adapted)

    uplift_dir = job / "uplift"
    panel = job / "panel.parquet"
    uplift = ROOT / "pipeline_up_lift"
    with stage("uplift panel"):
        command(job / "02-uplift-panel.log", uplift / "panel.py",
                "--data", adapted, "--output", panel, env=env)
    with stage("uplift training and prediction"):
        command(job / "03-uplift-model.log", uplift / "model.py",
                "--data", adapted, "--panel", panel, "--artifacts", uplift_dir, env=env)
    with stage("uplift validation"):
        command(job / "04-uplift-validation.log", uplift / "check.py", "--data", adapted,
                "--panel", panel, "--predictions", uplift_dir / "uplift_predictions.parquet", env=env)

    final = job / "final"
    with stage("final artifact assembly"):
        command(job / "05-build-artifacts.log", ROOT / "build_artifacts.py",
                "--data", args.data, "--segmentation-run", segmentation_run,
                "--uplift-dir", uplift_dir, "--artifacts", final, "--objective", args.objective, env=env)
    with stage("final artifact checks"):
        validate_artifacts(args.data, final)
    with stage("publish final artifacts"):
        publish_artifacts(final, args.artifacts)
    print(f"Published {args.artifacts}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--artifacts", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    parser.add_argument("--objective", choices=("profit", "score"), default="profit")
    parser.add_argument("--check-only", action="store_true", help="Validate existing artifacts without training")
    args = parser.parse_args()
    args.data, args.artifacts, args.runs_dir = (
        args.data.resolve(), args.artifacts.resolve(), args.runs_dir.resolve()
    )
    if args.check_only:
        with stage("final artifact checks"):
            validate_artifacts(args.data, args.artifacts)
    else:
        run(args)


if __name__ == "__main__":
    main()
