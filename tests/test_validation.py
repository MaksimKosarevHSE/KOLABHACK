"""Independent, arithmetic and boundary checks for customer segmentation."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from segmentation.validation import ValidationError, build_profiles, validate_outputs
from segmentation.dataset import build_client_features


def _small_outputs():
    features = pd.DataFrame([
        dict(user_id=1, monthly_spend=15., monthly_tx_count=2/12,
             average_check=90., active_months=1, active_month_share=1/12,
             spend_stability=.2, annual_spend=180., transaction_count=2,
             refund_count=1, refund_amount=10., refund_share=1/3,
             top_category_id=1, online_share=.5, nfc_share=.5,
             cat_share_1=2/3, cat_share_2=1/3, u_age_at_window_end=40,
             u_income_rub_year=100_000),
        dict(user_id=2, monthly_spend=20., monthly_tx_count=1/12,
             average_check=240., active_months=1, active_month_share=1/12,
             spend_stability=.2, annual_spend=240., transaction_count=1,
             refund_count=0, refund_amount=0., refund_share=0.,
             top_category_id=2, online_share=1., nfc_share=0.,
             cat_share_1=0., cat_share_2=1., u_age_at_window_end=30,
             u_income_rub_year=200_000),
        dict(user_id=3, monthly_spend=0., monthly_tx_count=0.,
             average_check=0., active_months=0, active_month_share=0.,
             spend_stability=0., annual_spend=0., transaction_count=0,
             refund_count=1, refund_amount=20., refund_share=1.,
             top_category_id=None, online_share=0., nfc_share=0.,
             cat_share_1=0., cat_share_2=0., u_age_at_window_end=50,
             u_income_rub_year=np.nan),
    ])
    baseline = pd.DataFrame([
        (1, 1, 10., 120., 1), (1, 2, 5., 60., 1),
        (2, 1, 0., 0., 0), (2, 2, 20., 240., 1),
        (3, 1, 0., 0., 0), (3, 2, 0., 0., 0),
    ], columns=["user_id", "category_id", "baseline_monthly_spend",
                "spend_2024", "n_purchases_2024"])
    assignments = pd.DataFrame({"user_id": [1, 2, 3], "segment_id": [0, 0, -1]})
    categories = pd.DataFrame({"category_id": [1, 2], "name": ["Еда", "Транспорт"]})
    return features, baseline, assignments, categories


def test_valid_outputs_and_json_report():
    features, baseline, assignments, _ = _small_outputs()
    report = validate_outputs(features, baseline, assignments)
    assert report["status"] == "passed"
    assert report["summary"]["inactive_users"] == 1
    assert report["summary"]["checks_total"] >= 20
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("column,value,check", [
    ("monthly_spend", 180., "monthly_spend_12"),
    ("monthly_tx_count", 2., "monthly_tx_count_12"),
    ("active_month_share", 1., "active_month_share_12"),
    ("average_check", 180., "average_check_formula"),
    ("refund_share", 1., "refund_share_formula"),
    ("cat_share_1", .5, "category_share_sum"),
])
def test_formula_failures_are_reported(column, value, check):
    features, baseline, assignments, _ = _small_outputs()
    features.loc[0, column] = value
    with pytest.raises(ValidationError) as exc:
        validate_outputs(features, baseline, assignments)
    assert exc.value.report["checks"][check]["passed"] is False


def test_baseline_and_assignment_errors_are_rejected():
    features, baseline, assignments, _ = _small_outputs()
    baseline.loc[0, "spend_2024"] += 1
    with pytest.raises(ValidationError) as exc:
        validate_outputs(features, baseline, assignments)
    assert exc.value.report["checks"]["baseline_spend_reconciles"]["passed"] is False

    features, baseline, assignments, _ = _small_outputs()
    assignments.loc[2, "segment_id"] = 0
    with pytest.raises(ValidationError) as exc:
        validate_outputs(features, baseline, assignments)
    assert exc.value.report["checks"]["inactive_assignment"]["passed"] is False


def test_duplicate_and_missing_users_are_rejected():
    features, baseline, assignments, _ = _small_outputs()
    assignments = pd.concat([assignments, assignments.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValidationError) as exc:
        validate_outputs(features, baseline, assignments)
    assert exc.value.report["checks"]["assignments_unique_users"]["passed"] is False


def test_profile_uses_raw_values_and_separates_two_category_shares():
    features, baseline, assignments, categories = _small_outputs()
    profiles, category_profiles = build_profiles(features, baseline, assignments, categories)
    active = profiles.set_index("segment_id").loc[0]
    assert active.users_count == 2
    assert active.avg_monthly_spend == 17.5
    assert active.avg_age == 35
    assert active.avg_income == 150_000
    assert active.previous_cashback_response is None
    category = category_profiles.set_index(["segment_id", "category_id"]).loc[(0, 1)]
    assert category.mean_individual_share == pytest.approx(1/3)
    assert category.pooled_spend_share == pytest.approx(120/420)
    assert category.baseline_monthly_spend == 10
    inactive = profiles.set_index("segment_id").loc[-1]
    assert inactive.segment_name == "Без покупок в 2024"
    assert inactive.cashback_response is None


def test_nonfinite_behavior_is_visible():
    features, baseline, assignments, _ = _small_outputs()
    features.loc[0, "online_share"] = np.inf
    with pytest.raises(ValidationError) as exc:
        validate_outputs(features, baseline, assignments)
    assert exc.value.report["checks"]["finite_behavior"]["passed"] is False


def _write_raw_fixture(folder, extra_2025_amount=999.):
    pd.DataFrame({"user_id": [1, 2, 3], "income_rub_year": [100_000, 200_000, None]}).to_parquet(
        folder / "users.parquet", index=False)
    pd.DataFrame({"category_id": [1, 2], "name": ["Еда", "Транспорт"]}).to_parquet(
        folder / "categories.parquet", index=False)
    rows = [
        (1, 1, "2023-12-31 23:59", 500., 1, "Online", None),
        (2, 1, "2024-01-01 00:00", 120., 1, "Online", None),
        (2, 1, "2024-01-01 00:00", 120., 1, "Online", None),  # exact duplicate
        (3, 1, "2024-02-01 12:00", -20., 1, "Chip", None),
        (4, 1, "2024-03-01 12:00", 40., 1, "Chip", "declined"),
        (5, 1, "2024-12-31 23:59", 60., 2, "NFC", None),
        (6, 1, "2025-01-01 00:00", extra_2025_amount, 1, "Online", None),
        (7, 3, "2025-10-01 00:00", 200., 2, "Chip", None),
        (8, 1, "2024-06-01 12:00", 100., 2, "Chip", None),
        (8, 1, "2024-06-01 12:00", 200., 2, "Chip", None),  # conflicting ID
    ]
    pd.DataFrame(rows, columns=["tx_id", "user_id", "ts", "amount_rub",
                                "category_id", "channel", "error"]).to_parquet(
                                    folder / "transactions.parquet", index=False)


def test_raw_2024_boundaries_refunds_duplicates_and_zero_months(tmp_path):
    _write_raw_fixture(tmp_path)
    features, baseline, quality = build_client_features(tmp_path)
    assert features.user_id.tolist() == [1, 2, 3]
    user = features.set_index("user_id").loc[1]
    assert user.annual_spend == 180
    assert user.monthly_spend == 15  # denominator includes ten zero months
    assert user.monthly_tx_count == pytest.approx(2/12)
    assert user.average_check == 90
    assert user.active_months == 2
    assert user.refund_count == 1
    assert user.refund_amount == 20
    assert user.refund_share == pytest.approx(1/3)
    monthly = np.array([120., *([0.] * 10), 60.])
    expected_stability = 1 / (1 + monthly.std(ddof=0) / monthly.mean())
    assert user.spend_stability == pytest.approx(expected_stability)
    assert features.loc[features.user_id.isin([2, 3]), "transaction_count"].eq(0).all()
    assert quality["exact_duplicate_tx_rows_excluded"] == 1
    assert quality["conflicting_tx_id_groups_excluded"] == 1
    assert quality["failed_transaction_rows_excluded"] == 1
    assert baseline.loc[baseline.user_id.eq(1), "spend_2024"].sum() == 180
    assert baseline.loc[baseline.user_id.eq(1), "n_purchases_2024"].sum() == 2
    assert len(baseline) == 6

    assignments = pd.DataFrame({"user_id": [1, 2, 3], "segment_id": [0, -1, -1]})
    assert validate_outputs(features, baseline, assignments)["status"] == "passed"

    _write_raw_fixture(tmp_path, extra_2025_amount=999_999.)
    later_features, later_baseline, _ = build_client_features(tmp_path)
    pd.testing.assert_frame_equal(features, later_features)
    pd.testing.assert_frame_equal(baseline, later_baseline)
