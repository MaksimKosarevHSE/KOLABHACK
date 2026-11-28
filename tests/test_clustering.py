"""Behavioral clustering contracts on a small controlled customer sample."""

from __future__ import annotations

import io
import joblib
import numpy as np
import pandas as pd
import pytest

from segmentation_pipeline.model import fit_compare, predict


def _customers(n: int = 72) -> pd.DataFrame:
    rng = np.random.default_rng(8)
    group = np.arange(n) % 4
    spend = (group + 1) * 1000 + rng.normal(0, 75, n)
    transactions = (group + 2) * 2 + rng.integers(0, 2, n)
    share = np.clip(group / 4 + rng.normal(0, 0.04, n), 0, 1)
    return pd.DataFrame({
        "user_id": np.arange(n),
        "monthly_spend": spend,
        "annual_spend": spend * 12,
        "monthly_tx_count": transactions,
        "average_check": spend / transactions,
        "active_month_share": (group + 7) / 12,
        "spend_stability": 1 - group / 10,
        "online_share": share,
        "nfc_share": 1 - share,
        "cat_share_1": share,
        "cat_share_2": 1 - share,
        "cashback_rub": rng.normal(0, 1000, n),
        "segment": group,
    })


CONFIG = {
    "seed": 13,
    "k_min": 4,
    "k_max": 4,
    "resample_repeats": 1,
    "silhouette_sample_size": 60,
    "candidates": [{
        "name": "test_direct",
        "category_transform": "direct",
        "block_weights": {"scale_frequency": 1, "categories": 1, "regularity": 1, "channels": 1},
        "pca": False,
    }],
}


def test_fit_predict_round_trip_and_profile_exclusion() -> None:
    frame = _customers()
    inactive = frame.iloc[[0]].copy()
    inactive["user_id"] = 999
    inactive[["annual_spend", "monthly_spend", "monthly_tx_count"]] = 0
    frame = pd.concat([frame, inactive], ignore_index=True)
    fitted = fit_compare(frame, CONFIG)
    assert fitted["assignments"].loc[len(frame) - 1, "segment_id"] == -1
    assert np.isfinite(fitted["matrix"]).all()
    assert all(c not in fitted["feature_schema"]["feature_columns"] for c in ["cashback_rub", "segment", "annual_spend"])
    assert fitted["comparison"]["k"].tolist() == [1, 4]
    artifact = io.BytesIO()
    joblib.dump(fitted["pipeline"], artifact)
    artifact.seek(0)
    loaded = joblib.load(artifact)
    np.testing.assert_array_equal(predict(loaded, frame), fitted["assignments"]["segment_id"].to_numpy())
    changed = frame.copy()
    changed["cashback_rub"] *= -1000
    changed["segment"] = 9999
    np.testing.assert_array_equal(predict(loaded, changed), predict(loaded, frame))


def test_missing_and_constant_model_columns_are_explicit() -> None:
    frame = _customers()
    frame["cat_share_3"] = np.nan
    frame["cat_share_4"] = 0.0
    result = fit_compare(frame, CONFIG)
    assert "cat_share_3" in result["feature_schema"]["dropped_all_missing"]
    assert "cat_share_4" in result["feature_schema"]["dropped_constant"]
    assert np.isfinite(result["matrix"]).all()
    with pytest.raises(ValueError, match="exceeds"):
        fit_compare(frame, {**CONFIG, "k": 100})


def test_mapping_orders_active_segments_by_monthly_spend() -> None:
    frame = _customers()
    result = fit_compare(frame, CONFIG)
    merged = frame.merge(result["assignments"], on="user_id")
    medians = merged.groupby("segment_id")["monthly_spend"].median()
    assert medians.is_monotonic_increasing
    assert sorted(result["pipeline"]["mapping"].values()) == list(range(result["selected"]["k"]))


def test_exact_minimum_segment_count_overrides_share() -> None:
    result = fit_compare(_customers(), {**CONFIG, "min_segment_count": 25})
    assert set(result["comparison"]["minimum_segment_count_threshold"]) == {25}
    assert result["selected"]["minimum_segment_count_threshold"] == 25
    assert result["selected"]["min_segment_share_threshold"] is None
    with pytest.raises(ValueError, match="positive integer"):
        fit_compare(_customers(), {**CONFIG, "min_segment_count": 0})
