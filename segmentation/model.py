"""Reproducible 2024-only customer clustering.

``fit_compare`` accepts one row per customer. Only the behavioral columns
defined in ``preprocessing`` enter the model; profile, offer and response columns are
ignored. The returned pipeline is a joblib-serializable dictionary and can be
passed to ``predict`` after loading.

The default search compares direct/square-root category shares, balanced and
spend-oriented block weights, and an optional PCA variant. Each block is
normalized to unit *total* training variance before its configurable weight
is applied. Category columns are centered and normalized as a block, never
standardized one by one: a rare category therefore does not receive a large
weight solely because its variance is small.

Selection rule: require the configured minimum segment size and both seed and
resample ARI >= the configured threshold. Among eligible models, retain silhouette within 0.02
of the best, then Davies--Bouldin within 10% of the best in that shortlist;
prefer fewer segments, no PCA and higher stability. If no model meets both
constraints, choose the best available compromise and report this explicitly.
``k=1`` is a control/fallback and has no silhouette, DB or CH score.
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

from .preprocessing import BehaviorPreprocessor, DEFAULT_WEIGHTS, _numeric_column


def _active_mask(features: pd.DataFrame) -> np.ndarray:
    """Positive 2024 purchase spend distinguishes no purchases from unknowns."""
    fields = [c for c in ("annual_spend", "monthly_spend") if c in features]
    if not fields:
        raise ValueError("annual_spend or monthly_spend is required")
    values = np.column_stack([_numeric_column(features, c) for c in fields])
    values[~np.isfinite(values)] = np.nan
    unknown = np.isnan(values).all(axis=1)
    if unknown.any():
        raise ValueError(f"purchase status is unknown for {int(unknown.sum())} customers")
    return np.nanmax(values, axis=1) > 0


def _validate_features(features: pd.DataFrame) -> None:
    if not isinstance(features, pd.DataFrame):
        raise TypeError("features must be a pandas.DataFrame")
    if "user_id" not in features:
        raise ValueError("user_id is required")
    if features["user_id"].isna().any() or features["user_id"].duplicated().any():
        raise ValueError("user_id must be non-null and unique")


def _default_candidates(config: dict[str, Any], n_features: int) -> list[dict[str, Any]]:
    custom = config.get("block_weights") or DEFAULT_WEIGHTS
    spend = {**custom, "scale_frequency": custom.get("scale_frequency", 1.0) * 1.5,
             "channels": custom.get("channels", 1.0) * 0.7}
    candidates = [
        {"name": "direct_balanced", "category_transform": "direct", "block_weights": custom, "pca": False},
        {"name": "sqrt_balanced", "category_transform": "sqrt", "block_weights": custom, "pca": False},
        {"name": "sqrt_spend", "category_transform": "sqrt", "block_weights": spend, "pca": False},
    ]
    if n_features >= int(config.get("pca_min_features", 12)):
        candidates.append({"name": "sqrt_balanced_pca90", "category_transform": "sqrt", "block_weights": custom,
                           "pca": True, "pca_variance": 0.90})
        if abs(float(config.get("pca_variance", 0.97)) - 0.90) > 1e-12:
            candidates.append({"name": "sqrt_balanced_pca_configured", "category_transform": "sqrt", "block_weights": custom,
                               "pca": True, "pca_variance": float(config.get("pca_variance", 0.97))})
    return candidates


def _make_model(k: int, seed: int, n_samples: int, config: dict[str, Any]):
    n_init = int(config.get("n_init", 10))
    if n_samples >= int(config.get("minibatch_threshold", 50_000)):
        return MiniBatchKMeans(
            n_clusters=k,
            random_state=seed,
            n_init=n_init,
            batch_size=int(config.get("minibatch_size", 4096)),
        )
    return KMeans(n_clusters=k, random_state=seed, n_init=n_init)


def _fit_pipeline(
    frame: pd.DataFrame, candidate: dict[str, Any], k: int, seed: int, config: dict[str, Any]
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    weights = {**DEFAULT_WEIGHTS, **candidate.get("block_weights", {})}
    preprocessor = BehaviorPreprocessor(candidate["category_transform"], weights)
    matrix = preprocessor.fit_transform(frame)
    pca = None
    if candidate.get("pca") and matrix.shape[1] >= int(config.get("pca_min_features", 12)) and len(matrix) > 2:
        pca = PCA(n_components=float(candidate.get("pca_variance", config.get("pca_variance", 0.97))), svd_solver="full")
        matrix = pca.fit_transform(matrix)
    unique_points = np.unique(matrix, axis=0).shape[0]
    if k > min(len(frame), unique_points):
        raise ValueError(f"k={k} exceeds sample or unique-point count")
    model = _make_model(k, seed, len(frame), config)
    labels = model.fit_predict(matrix)
    pipeline = {
        "preprocessor": preprocessor,
        "pca": pca,
        "model": model,
        "mapping": {},
        "feature_schema": preprocessor.schema(),
        "k": k,
        "seed": seed,
        "candidate": candidate["name"],
    }
    pipeline["feature_schema"]["pca_components"] = int(pca.n_components_) if pca is not None else None
    pipeline["feature_schema"]["pca_variance_target"] = (
        float(candidate.get("pca_variance", config.get("pca_variance", 0.97))) if pca is not None else None
    )
    pipeline["feature_schema"]["pca_explained_variance"] = (
        float(pca.explained_variance_ratio_.sum()) if pca is not None else None
    )
    return pipeline, matrix, labels


def _transform_pipeline(pipeline: dict[str, Any], frame: pd.DataFrame) -> np.ndarray:
    matrix = pipeline["preprocessor"].transform(frame)
    if pipeline["pca"] is not None:
        matrix = pipeline["pca"].transform(matrix)
    if not np.isfinite(matrix).all():
        raise ValueError("model matrix contains non-finite values")
    return matrix


def _stability(
    frame: pd.DataFrame,
    candidate: dict[str, Any],
    k: int,
    reference_pipeline: dict[str, Any],
    config: dict[str, Any],
    seed: int,
) -> tuple[float, float]:
    if k == 1:
        return 1.0, 1.0
    n = len(frame)
    rng = np.random.default_rng(seed + 911)
    control_size = min(n, int(config.get("stability_control_size", 500)))
    control_index = np.sort(rng.choice(n, size=control_size, replace=False))
    control = frame.iloc[control_index]
    reference = reference_pipeline["model"].predict(_transform_pipeline(reference_pipeline, control))
    try:
        alt, _, _ = _fit_pipeline(frame, candidate, k, seed + 1, config)
        seed_ari = float(adjusted_rand_score(reference, alt["model"].predict(_transform_pipeline(alt, control))))
    except ValueError:
        seed_ari = np.nan
    resample_scores = []
    fraction = float(config.get("resample_fraction", 0.8))
    repeats = int(config.get("resample_repeats", 2))
    if not 0 < fraction <= 1 or repeats < 1:
        raise ValueError("resample_fraction must be in (0, 1] and resample_repeats >= 1")
    train_size = max(k, int(np.ceil(n * fraction)))
    for repeat in range(repeats):
        sample_index = rng.choice(n, size=train_size, replace=False)
        try:
            fitted, _, _ = _fit_pipeline(frame.iloc[sample_index], candidate, k, seed + 101 + repeat, config)
            predicted = fitted["model"].predict(_transform_pipeline(fitted, control))
            resample_scores.append(float(adjusted_rand_score(reference, predicted)))
        except ValueError:
            resample_scores.append(np.nan)
    valid = [score for score in resample_scores if np.isfinite(score)]
    return seed_ari, float(np.mean(valid)) if valid else np.nan


def _metric_row(
    matrix: np.ndarray,
    labels: np.ndarray,
    pipeline: dict[str, Any],
    candidate: dict[str, Any],
    config: dict[str, Any],
    seed_ari: float,
    resample_ari: float,
) -> dict[str, Any]:
    n = len(labels)
    k = pipeline["k"]
    counts = np.bincount(labels, minlength=k)
    shares = counts / n
    min_share = float(shares.min())
    threshold = float(config.get("min_segment_share", 0.02))
    count_override = config.get("min_segment_count")
    minimum_count = int(count_override) if count_override is not None else max(1, math.floor(threshold * n))
    small_share = float(shares[counts < minimum_count].sum())
    actual_k = int(np.count_nonzero(counts))
    if k > 1 and 1 < actual_k < n:
        sample_size = min(n, int(config.get("silhouette_sample_size", 500)))
        silhouette = float(silhouette_score(matrix, labels, sample_size=sample_size, random_state=int(config.get("seed", 42))))
        db = float(davies_bouldin_score(matrix, labels))
        ch = float(calinski_harabasz_score(matrix, labels))
    else:
        silhouette = db = ch = np.nan
    eligible = bool(
        k > 1
        and actual_k == k
        and int(counts.min()) >= minimum_count
        and np.isfinite(seed_ari)
        and np.isfinite(resample_ari)
        and min(seed_ari, resample_ari) >= float(config.get("ari_threshold", 0.75))
    )
    return {
        "candidate": candidate["name"],
        "category_transform": candidate["category_transform"],
        "block_weights": json.dumps(pipeline["preprocessor"].block_weights, sort_keys=True),
        "pca": pipeline["pca"] is not None,
        "pca_components": pipeline["feature_schema"]["pca_components"],
        "pca_variance_target": pipeline["feature_schema"]["pca_variance_target"],
        "pca_explained_variance": pipeline["feature_schema"]["pca_explained_variance"],
        "algorithm": type(pipeline["model"]).__name__,
        "k": k,
        "n_active": n,
        "n_clusters_observed": actual_k,
        "silhouette": silhouette,
        "davies_bouldin": db,
        "calinski_harabasz": ch,
        "inertia": float(pipeline["model"].inertia_),
        "cluster_sizes": json.dumps(counts.tolist()),
        "min_segment_share": min_share,
        "minimum_segment_count_threshold": minimum_count,
        "small_segment_client_share": small_share,
        "seed_ari": seed_ari,
        "resample_ari": resample_ari,
        "stability_ari": float(min(seed_ari, resample_ari)) if np.isfinite(seed_ari) and np.isfinite(resample_ari) else np.nan,
        "eligible": eligible,
        "selected": False,
    }


def _select(comparison: pd.DataFrame, config: dict[str, Any]) -> tuple[int, str]:
    viable = comparison[(comparison["eligible"]) & comparison["silhouette"].notna()]
    if not viable.empty:
        best_silhouette = viable["silhouette"].max()
        near = viable[viable["silhouette"] >= best_silhouette - 0.02]
        best_db = near["davies_bouldin"].min()
        near = near[near["davies_bouldin"] <= best_db * 1.10]
        chosen = near.sort_values(
            ["k", "pca", "stability_ari", "silhouette", "candidate"],
            ascending=[True, True, False, False, True],
        ).index[0]
        return int(chosen), "size and stability constraints met"
    viable = comparison[(comparison["k"] > 1) & comparison["silhouette"].notna()].copy()
    if not viable.empty:
        viable["size_ok"] = viable["min_segment_share"] * viable["n_active"] >= viable["minimum_segment_count_threshold"] - 1e-9
        chosen = viable.sort_values(
            ["size_ok", "stability_ari", "min_segment_share", "silhouette", "k", "pca"],
            ascending=[False, False, False, False, True, True],
            na_position="last",
        ).index[0]
        return int(chosen), "no model met both constraints; selected best available compromise"
    return int(comparison.index[0]), "only k=1 was feasible"


def fit_compare(features: pd.DataFrame, config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Fit bounded KMeans candidates and return assignments, diagnostics and model.

    ``active_index`` contains integer row positions in the supplied DataFrame.
    ``matrix`` is the selected model's active-customer matrix, after PCA if used.
    """
    config = dict(config or {})
    min_segment_count = config.get("min_segment_count")
    if min_segment_count is not None and (isinstance(min_segment_count, bool) or int(min_segment_count) != min_segment_count or min_segment_count < 1):
        raise ValueError("min_segment_count must be a positive integer")
    pca_variance = float(config.get("pca_variance", 0.97))
    if not 0 < pca_variance < 1:
        raise ValueError("pca_variance must be in (0, 1)")
    _validate_features(features)
    active_index = np.flatnonzero(_active_mask(features))
    assignments = pd.DataFrame({"user_id": features["user_id"].to_numpy(), "segment_id": -1})
    if not len(active_index):
        schema = {"feature_columns": [], "inactivity_rule": "annual_spend or monthly_spend > 0"}
        return {
            "assignments": assignments,
            "comparison": pd.DataFrame(),
            "stability": pd.DataFrame(),
            "pipeline": {"preprocessor": None, "pca": None, "model": None, "mapping": {}, "feature_schema": schema, "k": 0},
            "feature_schema": schema,
            "selected": {"k": 0, "reason": "no active customers", "constraints_satisfied": True},
            "matrix": np.empty((0, 0)),
            "active_index": active_index,
        }
    active = features.iloc[active_index].reset_index(drop=True)
    category_count = sum(c.startswith("cat_share_") for c in active.columns)
    candidates = config.get("candidates") or _default_candidates(config, category_count + 7)
    if not candidates:
        raise ValueError("at least one candidate is required")
    seed = int(config.get("seed", 42))
    first_k = int(config.get("k_min", 4))
    last_k = int(config.get("k_max", 10))
    if first_k < 2 or last_k < first_k:
        raise ValueError("require 2 <= k_min <= k_max")
    explicit_k = config.get("k")
    if explicit_k is not None and int(explicit_k) < 1:
        raise ValueError("k must be positive")
    rows: list[dict[str, Any]] = []
    fitted: dict[tuple[str, int], tuple[dict[str, Any], np.ndarray, np.ndarray]] = {}
    for candidate in candidates:
        if "name" not in candidate or "category_transform" not in candidate:
            raise ValueError("each candidate needs name and category_transform")
        # k=1 provides an inertia reference even when 4..10 are infeasible.
        try:
            baseline = _fit_pipeline(active, candidate, 1, seed, config)
        except ValueError as exc:
            if "all model features" in str(exc):
                raise
            raise
        matrix = baseline[1]
        unique_points = np.unique(matrix, axis=0).shape[0]
        maximum = min(len(active), unique_points, last_k)
        k_values = [1]
        if explicit_k is not None:
            if int(explicit_k) > maximum:
                raise ValueError(f"k={explicit_k} exceeds active customers/unique points/maximum")
            if int(explicit_k) != 1:
                k_values.append(int(explicit_k))
        elif maximum >= first_k:
            k_values.extend(range(first_k, maximum + 1))
        for k in k_values:
            if k == 1:
                pipeline, transformed, labels = baseline
            else:
                pipeline, transformed, labels = _fit_pipeline(active, candidate, k, seed, config)
            seed_ari, resample_ari = _stability(active, candidate, k, pipeline, config, seed)
            rows.append(_metric_row(transformed, labels, pipeline, candidate, config, seed_ari, resample_ari))
            fitted[(candidate["name"], k)] = (pipeline, transformed, labels)
    comparison = pd.DataFrame(rows)
    selected_index, reason = _select(comparison, config)
    comparison.loc[selected_index, "selected"] = True
    chosen = comparison.loc[selected_index]
    pipeline, matrix, raw_labels = fitted[(str(chosen["candidate"]), int(chosen["k"]))]
    spends = _numeric_column(active, "monthly_spend")
    order = sorted(
        np.unique(raw_labels).tolist(),
        key=lambda label: (float(np.nanmedian(spends[raw_labels == label])), int(label)),
    )
    mapping = {int(raw): int(segment) for segment, raw in enumerate(order)}
    pipeline["mapping"] = mapping
    assignments.loc[active_index, "segment_id"] = [mapping[int(label)] for label in raw_labels]
    schema = pipeline["feature_schema"]
    schema["segment_mapping"] = mapping
    selected = {
        "candidate": str(chosen["candidate"]),
        "k": int(chosen["k"]),
        "category_transform": str(chosen["category_transform"]),
        "block_weights": json.loads(str(chosen["block_weights"])),
        "pca": bool(chosen["pca"]),
        "pca_components": int(chosen["pca_components"]) if pd.notna(chosen["pca_components"]) else None,
        "pca_variance_target": float(chosen["pca_variance_target"]) if pd.notna(chosen["pca_variance_target"]) else None,
        "pca_explained_variance": float(chosen["pca_explained_variance"]) if pd.notna(chosen["pca_explained_variance"]) else None,
        "algorithm": str(chosen["algorithm"]),
        "seed": seed,
        "n_init": int(config.get("n_init", 10)),
        "min_segment_share_threshold": None if min_segment_count is not None else float(config.get("min_segment_share", 0.02)),
        "minimum_segment_count_threshold": int(chosen["minimum_segment_count_threshold"]),
        "ari_threshold": float(config.get("ari_threshold", 0.75)),
        "constraints_satisfied": bool(chosen["eligible"]),
        "reason": reason,
        "mapping": mapping,
        "silhouette": float(chosen["silhouette"]) if pd.notna(chosen["silhouette"]) else None,
        "seed_ari": float(chosen["seed_ari"]),
        "resample_ari": float(chosen["resample_ari"]),
    }
    stability = comparison[[
        "candidate", "k", "seed_ari", "resample_ari", "stability_ari",
        "min_segment_share", "small_segment_client_share", "eligible", "selected",
    ]].copy()
    return {
        "assignments": assignments,
        "comparison": comparison,
        "stability": stability,
        "pipeline": pipeline,
        "feature_schema": schema,
        "selected": selected,
        "matrix": matrix,
        "active_index": active_index,
    }


def predict(pipeline: dict[str, Any], features: pd.DataFrame) -> np.ndarray:
    """Assign saved segment IDs to rows in order; inactive customers receive -1."""
    _validate_features(features)
    result = np.full(len(features), -1, dtype=np.int64)
    active_index = np.flatnonzero(_active_mask(features))
    if not len(active_index):
        return result
    if pipeline["model"] is None:
        raise ValueError("pipeline was fitted without active customers")
    active = features.iloc[active_index]
    raw = pipeline["model"].predict(_transform_pipeline(pipeline, active))
    mapping = pipeline["mapping"]
    result[active_index] = [mapping[int(label)] for label in raw]
    return result
