"""Behavioral feature definitions and source safety checks."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from segmentation.dataset import build_client_features


def _fixture(directory: Path, include_2025: bool = False) -> None:
    pd.DataFrame({"user_id": [1, 2, 3], "income_rub_year": [100, 200, None],
                  "gender": ["Female ", "MALE", "F"]}).to_parquet(
        directory / "users.parquet", index=False
    )
    pd.DataFrame({"category_id": [10, 20], "name": ["a", "b"]}).to_parquet(
        directory / "categories.parquet", index=False
    )
    rows = [
        (1, 1, "2024-01-01 00:00", 120.0, 10, " Online ", None),
        (1, 1, "2024-01-01 00:00", 120.0, 10, " Online ", None),  # exact duplicate
        (2, 1, "2024-12-31 23:59", 60.0, 20, "nfc", None),
        (3, 1, "2024-01-03 00:00", -20.0, 10, "chip", None),
        (4, 1, "2024-02-01 00:00", 500.0, 10, "chip", "declined"),
        (5, 1, "2024-02-01 00:00", 0.0, 10, "chip", None),
        (6, 1, "2024-02-01 00:00", 10.0, 10, "chip", None),
        (6, 1, "2024-02-01 00:00", 20.0, 10, "chip", None),  # conflicting ID
        (7, 2, "2024-03-01 00:00", -5.0, 10, "chip", None),
        (8, 1, "2024-04-01 00:00", 200.0, 99, "chip", None),  # unknown category
    ]
    if include_2025:
        rows.extend([
            (1, 1, "2025-01-01 00:00", 9000.0, 20, "online", None),
            (9, 2, "2025-09-01 00:00", 8000.0, 10, "nfc", None),
        ])
    transactions = pd.DataFrame(rows, columns=[
        "tx_id", "user_id", "ts", "amount_rub", "category_id", "channel", "error"
    ])
    transactions["cashback_rub"] = 0.0
    transactions.loc[1, "cashback_rub"] = 100.0  # payout cannot affect deduplication
    transactions.to_parquet(directory / "transactions.parquet", index=False)


def test_2024_features_and_baseline(tmp_path: Path) -> None:
    _fixture(tmp_path)
    features, baseline, quality = build_client_features(tmp_path)
    assert features["user_id"].tolist() == [1, 2, 3]
    assert len(baseline) == 6
    by_user = features.set_index("user_id")
    first = by_user.loc[1]
    assert first["annual_spend"] == 180
    assert first["monthly_spend"] == 15
    assert first["monthly_tx_count"] == 2 / 12
    assert first["average_check"] == 90
    assert first["active_months"] == 2
    assert first["active_month_share"] == 2 / 12
    assert first["transaction_count"] == 2
    assert first["refund_count"] == 1
    assert first["refund_amount"] == 20
    assert first["refund_share"] == 1 / 3
    assert first["online_share"] == 0.5
    assert first["nfc_share"] == 0.5
    assert first["top_category_id"] == 10
    assert first["cat_share_10"] == 2 / 3
    assert first["cat_share_20"] == 1 / 3
    months = np.array([120, *([0] * 10), 60], dtype=float)
    assert np.isclose(first["spend_stability"], 1 / (1 + months.std() / months.mean()))
    assert by_user.loc[2, "transaction_count"] == 0
    assert by_user.loc[2, "refund_count"] == 1
    assert by_user.loc[2, "refund_share"] == 1
    assert by_user.loc[2, "average_check"] == 0
    assert by_user.loc[2, "spend_stability"] == 0
    assert pd.isna(by_user.loc[2, "top_category_id"])
    assert by_user.loc[3, "annual_spend"] == 0
    assert by_user.loc[3, "refund_share"] == 0
    assert "u_income_rub_year" in features
    assert features["u_gender"].tolist() == ["Female", "Male", "Female"]
    assert quality["normalized_profile_value_counts"]["gender"] == 3
    assert baseline["spend_2024"].sum() == features["annual_spend"].sum() == 180
    assert baseline["baseline_monthly_spend"].sum() == 15
    assert quality["exact_duplicate_tx_rows_excluded"] == 1
    assert quality["conflicting_tx_id_groups_excluded"] == 1
    assert quality["conflicting_tx_id_rows_excluded"] == 2
    assert quality["failed_transaction_rows_excluded"] == 1
    assert quality["positive_rows_with_invalid_category_excluded"] == 1
    assert quality["users_without_positive_purchases_2024"] == 2


def test_2025_rows_do_not_change_features(tmp_path: Path) -> None:
    _fixture(tmp_path)
    features_before, baseline_before, _ = build_client_features(tmp_path)
    _fixture(tmp_path, include_2025=True)
    features_after, baseline_after, _ = build_client_features(tmp_path)
    pd.testing.assert_frame_equal(features_before, features_after)
    pd.testing.assert_frame_equal(baseline_before, baseline_after)


def test_intermediate_rejects_offer_columns(tmp_path: Path) -> None:
    _fixture(tmp_path)
    pd.DataFrame({
        "user_id": [1], "ts": ["2024-01-01"], "amount_rub": [120.0],
        "category_id": [10], "channel": ["Online"], "offer_rate_pct": [None],
    }).to_parquet(tmp_path / "dataset_without_offer.parquet", index=False)
    with pytest.raises(ValueError, match="offer/response columns"):
        build_client_features(tmp_path, source="intermediate")
