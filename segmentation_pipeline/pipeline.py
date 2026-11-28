"""2024-only customer segmentation: build, compare, save, and predict.

Run from the repository root with ``python -m segmentation_pipeline run``.
The 2025 campaign data is deliberately outside this module's input contract.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import resource
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import joblib
import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
import pyarrow
import sklearn

from .model import fit_compare, predict
from .dataset import build_client_features
from .validation import build_profiles, validate_outputs
from .reporting import _jsonable, _write_json, _plot_outputs, _make_report


ROOT = Path(__file__).resolve().parents[1]


def run(args: argparse.Namespace) -> Path:
    start = time.perf_counter()
    stage = {}
    data_dir = args.data_dir.resolve()
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    out = output_root / run_id
    out.mkdir(exist_ok=False)
    config = {
        "source": args.source,
        "input_run": str(args.input_run.resolve()) if args.input_run else None,
        "seed": args.seed,
        "k_min": args.k_min,
        "k_max": args.k_max,
        "pca_variance": args.pca_variance,
        "min_segment_share": args.min_segment_share if args.min_segment_share is not None else 0.02,
        "min_segment_count": args.min_segment_count if args.min_segment_count is not None else
                             (None if args.min_segment_share is not None else 25),
        "ari_threshold": args.min_stability_ari,
        "silhouette_sample_size": args.silhouette_sample_size,
        "minibatch_threshold": args.minibatch_threshold,
        "block_weights": {"scale_frequency": args.scale_weight, "categories": args.category_weight,
                          "regularity": args.regularity_weight, "channels": args.channel_weight},
    }
    _write_json(out / "config.json", config)

    t = time.perf_counter()
    if args.source == "verified":
        if not args.input_run:
            raise ValueError("--input-run is required with --source verified")
        previous = args.input_run.resolve()
        old_metrics = json.loads((previous / "run_metrics.json").read_text(encoding="utf-8"))
        if old_metrics.get("input", {}).get("transaction_period_start") != "2024-01-01" or old_metrics.get("input", {}).get("transaction_period_end_exclusive") != "2025-01-01":
            raise ValueError("Input run does not document the required 2024 time window")
        for name in ("client_features_2024.parquet", "baseline_user_category_2024.parquet",
                     "data_quality_report.json"):
            expected_hash = old_metrics.get("artifact_sha256", {}).get(name)
            if not expected_hash or _sha256(previous / name) != expected_hash:
                raise ValueError(f"Unverified intermediate artifact: {name}")
        features = pd.read_parquet(previous / "client_features_2024.parquet")
        baseline = pd.read_parquet(previous / "baseline_user_category_2024.parquet")
        quality = json.loads((previous / "data_quality_report.json").read_text(encoding="utf-8"))
        quality["reused_verified_run"] = str(previous)
    else:
        features, baseline, quality = build_client_features(data_dir, source=args.source)
    stage["dataset_seconds"] = time.perf_counter() - t
    features.to_parquet(out / "client_features_2024.parquet", index=False)
    baseline.to_parquet(out / "baseline_user_category_2024.parquet", index=False)

    t = time.perf_counter()
    result = fit_compare(features, config)
    stage["model_seconds"] = time.perf_counter() - t
    assignments = result["assignments"]
    comparison = result["comparison"]
    stability = result["stability"]
    pipeline = result["pipeline"]
    selected = result["selected"]

    t = time.perf_counter()
    validation = validate_outputs(features, baseline, assignments, pipeline)
    categories = pd.read_parquet(data_dir / "categories.parquet")
    profiles, category_profiles = build_profiles(features, baseline, assignments, categories)
    stage["validation_profiles_seconds"] = time.perf_counter() - t
    t_artifacts = time.perf_counter()
    names = profiles.set_index("segment_id")["segment_name"].to_dict()
    segments = features.merge(assignments, on="user_id", validate="one_to_one")
    segments["segment_name"] = segments["segment_id"].map(names)
    segments["cashback_response"] = None
    if "u_income_rub_year" in segments:
        segments["income_rub_year"] = segments["u_income_rub_year"]
    segments["transaction_count"] = segments["transaction_count"].astype(int)
    dashboard_segments = {"user_id", "segment_id", "segment_name", "monthly_spend",
                          "transaction_count", "average_check", "income_rub_year", "top_category_id",
                          "online_share", "refund_share", "cashback_response"}
    dashboard_profiles = {"segment_id", "segment_name", "users_count", "avg_age", "avg_income",
                          "avg_monthly_spend", "avg_transaction_count", "avg_check", "favorite_categories",
                          "online_share", "previous_cashback_response"}
    if not dashboard_segments <= set(segments) or not dashboard_profiles <= set(profiles):
        raise AssertionError("Calculated dashboard fields do not match the documented schema")
    segments.to_parquet(out / "customer_segments.parquet", index=False)
    profiles.to_parquet(out / "segment_profiles.parquet", index=False)
    category_profiles.to_parquet(out / "segment_category_profiles.parquet", index=False)
    comparison.to_csv(out / "model_comparison.csv", index=False)
    stability.to_csv(out / "stability_metrics.csv", index=False)
    _write_json(out / "data_quality_report.json", {**quality, "validation": validation})
    _write_json(out / "feature_schema.json", result["feature_schema"])
    joblib.dump(pipeline, out / "fitted_pipeline.joblib")

    t = time.perf_counter()
    loaded = joblib.load(out / "fitted_pipeline.joblib")
    again = predict(loaded, features)
    expected = assignments.set_index("user_id").loc[features["user_id"], "segment_id"].to_numpy()
    if not np.array_equal(again, expected):
        raise AssertionError("Loaded pipeline does not reproduce saved segment assignments")
    stage["reload_predict_seconds"] = time.perf_counter() - t
    _plot_outputs(out, comparison, stability, profiles, category_profiles)

    artifact_names = ["client_features_2024.parquet", "baseline_user_category_2024.parquet",
                      "customer_segments.parquet", "segment_profiles.parquet", "segment_category_profiles.parquet",
                      "model_comparison.csv", "stability_metrics.csv", "data_quality_report.json",
                      "run_metrics.json", "feature_schema.json", "fitted_pipeline.joblib", "config.json",
                      "segment_sizes.png", "segment_profiles.png", "k_selection.png", "elbow_inertia.png",
                      "stability.png", "report.md"]
    metrics = {
        "run_id": run_id,
        "stage_seconds": stage,
        "total_seconds": None,
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "memory_measurement": "resource.getrusage(RUSAGE_SELF).ru_maxrss, Linux peak resident set of this process, MiB",
        "n_clients": int(len(features)),
        "n_active_clients": int((features["transaction_count"] > 0).sum()),
        "n_transactions_input": quality.get("transactions_input", quality.get("rows_in_2024_before_deduplication")),
        "n_model_features": len(result["feature_schema"].get("matrix_columns", [])),
        "selected_model": selected,
        "seed": args.seed,
        "dependencies": {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__,
                         "pyarrow": pyarrow.__version__, "scikit_learn": sklearn.__version__, "joblib": joblib.__version__,
                         "matplotlib": matplotlib.__version__},
        "input": {"data_dir": str(data_dir), "source": args.source, "transaction_period_start": "2024-01-01",
                  "transaction_period_end_exclusive": "2025-01-01"},
        "artifacts": {n: str(out / n) for n in artifact_names},
        "artifact_sha256": {n: _sha256(out / n) for n in ("client_features_2024.parquet",
                                                         "baseline_user_category_2024.parquet",
                                                         "data_quality_report.json")},
        "reload_predict_matches": True,
    }
    _make_report(out, selected, comparison, profiles, quality, metrics)
    stage["artifacts_and_plots_seconds"] = time.perf_counter() - t_artifacts - stage["reload_predict_seconds"]
    metrics["total_seconds"] = time.perf_counter() - start
    metrics["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    _write_json(out / "run_metrics.json", metrics)
    print(json.dumps({"run_dir": str(out), "selected": _jsonable(selected),
                      "total_seconds": metrics["total_seconds"], "peak_rss_mb": metrics["peak_rss_mb"]},
                     ensure_ascii=False, indent=2))
    return out


def predict_command(args: argparse.Namespace) -> None:
    features = pd.read_parquet(args.features)
    pipeline = joblib.load(args.model)
    labels = predict(pipeline, features)
    out = args.out.resolve()
    if out.exists() and not args.overwrite:
        raise FileExistsError(f"Output already exists: {out}; use --overwrite explicitly")
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"user_id": features["user_id"], "segment_id": labels}).to_parquet(out, index=False)
    print(f"Saved {len(labels)} predictions to {out}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


