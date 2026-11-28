"""Independent checks and raw-value profiles for the 2024 customer segments."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


REQUIRED_FEATURES = {
    "user_id", "monthly_spend", "monthly_tx_count", "average_check",
    "active_months", "active_month_share", "spend_stability",
    "annual_spend", "transaction_count", "refund_count", "refund_amount",
    "refund_share", "top_category_id", "online_share", "nfc_share",
}
REQUIRED_BASELINE = {
    "user_id", "category_id", "baseline_monthly_spend", "spend_2024",
    "n_purchases_2024",
}
REQUIRED_ASSIGNMENTS = {"user_id", "segment_id"}
BEHAVIOR_NUMERIC = sorted(REQUIRED_FEATURES - {"user_id", "top_category_id"})


class ValidationError(ValueError):
    """Validation failure carrying the full JSON-safe report."""

    def __init__(self, report: dict[str, Any]):
        self.report = report
        failed = [name for name, result in report["checks"].items() if not result["passed"]]
        super().__init__("Customer output validation failed: " + ", ".join(failed))


def _close(left: Any, right: Any, *, atol: float = 1e-6) -> bool:
    return bool(np.allclose(np.asarray(left, dtype=float), np.asarray(right, dtype=float),
                            rtol=1e-9, atol=atol, equal_nan=False))


def _check_schema(frame: pd.DataFrame, required: set[str], label: str) -> None:
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{label}: missing columns {missing}")


def validate_outputs(
    features: pd.DataFrame,
    baseline: pd.DataFrame,
    assignments: pd.DataFrame,
    pipeline: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Check every customer, raw arithmetic, baseline, and optional fitted model.

    Returns a JSON-safe report or raises :class:`ValidationError` with the report
    attached. This function is deliberately independent of transaction ingestion;
    source-level date, error and duplicate policies are tested separately.
    """
    _check_schema(features, REQUIRED_FEATURES, "features")
    _check_schema(baseline, REQUIRED_BASELINE, "baseline")
    _check_schema(assignments, REQUIRED_ASSIGNMENTS, "assignments")
    shares = sorted(c for c in features if c.startswith("cat_share_"))
    if not shares:
        raise ValueError("features: no cat_share_<category_id> columns")

    checks: dict[str, dict[str, Any]] = {}

    def check(name: str, passed: bool, detail: str = "") -> None:
        checks[name] = {"passed": bool(passed), "detail": str(detail)}

    check("features_unique_users", features.user_id.notna().all() and
          features.user_id.is_unique and len(features) > 0)
    check("assignments_unique_users", assignments.user_id.notna().all() and
          assignments.user_id.is_unique)
    check("baseline_unique_keys", baseline[["user_id", "category_id"]].notna().all().all()
          and not baseline.duplicated(["user_id", "category_id"]).any())
    check("assignment_coverage", len(features) == len(assignments) and
          set(features.user_id) == set(assignments.user_id))
    check("baseline_coverage", set(baseline.user_id) == set(features.user_id))

    numeric = features[BEHAVIOR_NUMERIC + shares].apply(pd.to_numeric, errors="coerce")
    check("finite_behavior", bool(np.isfinite(numeric.to_numpy(dtype=float)).all()))
    nonnegative_cols = ["monthly_spend", "monthly_tx_count", "average_check",
                        "active_months", "annual_spend", "transaction_count",
                        "refund_count", "refund_amount"] + shares
    check("nonnegative_behavior", bool((numeric[nonnegative_cols] >= -1e-9).all().all()))
    integer_cols = ["active_months", "transaction_count", "refund_count"]
    check("integer_counts", all(_close(numeric[c], np.rint(numeric[c])) for c in integer_cols))
    check("month_range", bool(numeric.active_months.between(0, 12).all()))
    check("share_range", bool(numeric[["active_month_share", "online_share", "nfc_share",
                                      "refund_share"] + shares].ge(-1e-9).all().all() and
                              numeric[["active_month_share", "online_share", "nfc_share",
                                      "refund_share"] + shares].le(1 + 1e-9).all().all()))
    check("monthly_spend_12", _close(numeric.monthly_spend, numeric.annual_spend / 12))
    check("monthly_tx_count_12", _close(numeric.monthly_tx_count,
                                       numeric.transaction_count / 12))
    check("active_month_share_12", _close(numeric.active_month_share,
                                         numeric.active_months / 12))
    expected_check = np.divide(numeric.annual_spend, numeric.transaction_count,
                               out=np.zeros(len(numeric), dtype=float),
                               where=numeric.transaction_count.to_numpy() > 0)
    check("average_check_formula", _close(numeric.average_check, expected_check))
    expected_refund_share = np.divide(numeric.refund_count,
                                      numeric.transaction_count + numeric.refund_count,
                                      out=np.zeros(len(numeric), dtype=float),
                                      where=(numeric.transaction_count.to_numpy() +
                                             numeric.refund_count.to_numpy()) > 0)
    check("refund_share_formula", _close(numeric.refund_share, expected_refund_share))
    check("active_months_consistent", bool(((numeric.transaction_count > 0) ==
                                            (numeric.active_months > 0)).all()))
    check("stability_range", bool(numeric.spend_stability.between(0, 1).all()))

    purchase_mask = numeric.transaction_count > 0
    share_total = numeric[shares].sum(axis=1)
    check("category_share_sum", _close(share_total[purchase_mask],
                                       np.ones(int(purchase_mask.sum()))) and
          _close(share_total[~purchase_mask], np.zeros(int((~purchase_mask).sum()))))
    top_as_text = features.top_category_id.map(
        lambda value: str(int(value)) if pd.notna(value) and isinstance(value, (int, float, np.number))
        and float(value).is_integer() else str(value) if pd.notna(value) else None)
    max_shares = numeric[shares].max(axis=1)
    top_matches = pd.Series(False, index=features.index)
    for col in shares:
        category_id = col.removeprefix("cat_share_")
        top_matches |= (top_as_text == category_id).fillna(False) & (
            numeric[col] >= max_shares - 1e-9)
    check("top_category", bool(top_matches[purchase_mask].all() and
                               features.top_category_id[~purchase_mask].isna().all()))

    bnum = baseline[["baseline_monthly_spend", "spend_2024", "n_purchases_2024"]].apply(
        pd.to_numeric, errors="coerce")
    check("finite_baseline", bool(np.isfinite(bnum.to_numpy(dtype=float)).all()))
    check("nonnegative_baseline", bool((bnum >= -1e-9).all().all()))
    check("baseline_monthly_12", _close(bnum.baseline_monthly_spend, bnum.spend_2024 / 12))
    check("baseline_integer_count", _close(bnum.n_purchases_2024,
                                           np.rint(bnum.n_purchases_2024)))

    if checks["features_unique_users"]["passed"] and checks["baseline_unique_keys"]["passed"]:
        grouped = baseline.groupby("user_id", sort=False).agg(
            spend_2024=("spend_2024", "sum"),
            n_purchases_2024=("n_purchases_2024", "sum"),
        )
        joined = features.set_index("user_id").join(grouped, how="left")
        check("baseline_spend_reconciles", joined.spend_2024.notna().all() and
              _close(joined.annual_spend, joined.spend_2024))
        check("baseline_purchases_reconcile", joined.n_purchases_2024.notna().all() and
              _close(joined.transaction_count, joined.n_purchases_2024))
        bwide = baseline.pivot(index="user_id", columns="category_id", values="spend_2024")
        bwide.columns = bwide.columns.map(str)
        for col in shares:
            cid = col.removeprefix("cat_share_")
            if cid not in bwide:
                check(f"baseline_{col}", False, "category absent from baseline")
                continue
            spend = joined.annual_spend.to_numpy(dtype=float)
            expected = np.divide(bwide[cid].reindex(joined.index).fillna(0).to_numpy(dtype=float),
                                 spend, out=np.zeros(len(spend)), where=spend > 0)
            check(f"baseline_{col}", _close(joined[col], expected))

    if checks["assignment_coverage"]["passed"] and checks["features_unique_users"]["passed"]:
        aligned = assignments.set_index("user_id").reindex(features.user_id).segment_id
        segments = pd.to_numeric(aligned, errors="coerce")
        check("valid_segment_ids", segments.notna().all() and
              _close(segments, np.rint(segments)) and (segments >= -1).all())
        check("inactive_assignment", bool((segments.to_numpy() == -1).astype(bool).tolist() ==
                                          (~purchase_mask.to_numpy()).tolist()))
        if pipeline is not None:
            from .model import predict

            predicted = np.asarray(predict(pipeline, features))
            check("predict_reproduces_assignments", len(predicted) == len(features) and
                  np.array_equal(predicted, segments.to_numpy()))
            active_features = features.loc[purchase_mask]
            matrix = pipeline["preprocessor"].transform(active_features)
            if pipeline.get("pca") is not None:
                matrix = pipeline["pca"].transform(matrix)
            matrix = np.asarray(matrix)
            check("finite_model_matrix", matrix.ndim == 2 and
                  matrix.shape[0] == int(purchase_mask.sum()) and
                  bool(np.isfinite(matrix).all()))
            raw = pipeline["model"].predict(matrix)
            mapping = pipeline["mapping"]
            mapped = np.asarray([mapping.get(int(label), None) for label in raw])
            check("mapping_applied", None not in mapped and
                  np.array_equal(mapped, segments.to_numpy()[purchase_mask.to_numpy()]))

    summary = {
        "users": int(len(features)),
        "active_users": int(purchase_mask.sum()),
        "inactive_users": int((~purchase_mask).sum()),
        "categories": int(len(shares)),
        "checks_passed": int(sum(v["passed"] for v in checks.values())),
        "checks_total": int(len(checks)),
    }
    report = {"status": "passed" if all(v["passed"] for v in checks.values()) else "failed",
              "summary": summary, "checks": checks}
    if report["status"] != "passed":
        raise ValidationError(report)
    return report


def build_profiles(
    features: pd.DataFrame,
    baseline: pd.DataFrame,
    assignments: pd.DataFrame,
    categories: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Describe segments using untransformed 2024 spending and available profiles."""
    _check_schema(features, REQUIRED_FEATURES, "features")
    _check_schema(baseline, REQUIRED_BASELINE, "baseline")
    _check_schema(assignments, REQUIRED_ASSIGNMENTS, "assignments")
    _check_schema(categories, {"category_id"}, "categories")
    if features.user_id.duplicated().any() or assignments.user_id.duplicated().any():
        raise ValueError("features and assignments must contain one row per user")
    if set(features.user_id) != set(assignments.user_id):
        raise ValueError("assignments do not cover features")
    if categories.category_id.duplicated().any():
        raise ValueError("categories must have unique category_id")

    data = features.merge(assignments[["user_id", "segment_id"]], on="user_id",
                          how="left", validate="one_to_one")
    cat_name_col = "name" if "name" in categories else "slug" if "slug" in categories else None
    cat_names = dict(zip(categories.category_id.astype(str),
                         categories[cat_name_col].astype(str) if cat_name_col else
                         categories.category_id.astype(str)))
    share_cols = sorted(c for c in features if c.startswith("cat_share_"))
    profile_rows: list[dict[str, Any]] = []
    category_rows: list[dict[str, Any]] = []
    total_users = len(data)
    category_order = categories.category_id.tolist()
    amounts = baseline.merge(assignments[["user_id", "segment_id"]], on="user_id",
                             how="left", validate="many_to_one")
    spend_by_category = amounts.groupby(["segment_id", "category_id"], dropna=False)[
        "baseline_monthly_spend"].sum()
    for sid, group in data.groupby("segment_id", sort=True):
        sid = int(sid)
        median_spend = float(group.monthly_spend.median())
        profile: dict[str, Any] = {
            "segment_id": sid,
            "users_count": int(len(group)),
            "users_share": float(len(group) / total_users),
            "avg_monthly_spend": float(group.monthly_spend.mean()),
            "median_monthly_spend": median_spend,
            "avg_monthly_tx_count": float(group.monthly_tx_count.mean()),
            "avg_transaction_count": float(group.transaction_count.mean()),
            "median_transaction_count": float(group.transaction_count.median()),
            "avg_check": float(group.average_check.mean()),
            "median_check": float(group.average_check.median()),
            "avg_active_months": float(group.active_months.mean()),
            "avg_active_month_share": float(group.active_month_share.mean()),
            "avg_spend_stability": float(group.spend_stability.mean()),
            "online_share": float(group.online_share.mean()),
            "nfc_share": float(group.nfc_share.mean()),
            "avg_refund_count": float(group.refund_count.mean()),
            "avg_refund_amount": float(group.refund_amount.mean()),
            "avg_refund_share": float(group.refund_share.mean()),
            "annual_spend_total": float(group.annual_spend.sum()),
            "cashback_response": None,
            "previous_cashback_response": None,
        }
        # Profile fields are interpretation-only and may be absent or unknown.
        for source, destination in {
            "u_age": "avg_age", "u_age_at_window_end": "avg_age",
            "u_income_rub_year": "avg_income", "u_credit_score": "avg_credit_score",
            "u_num_cards": "avg_num_cards", "u_total_debt_rub": "avg_total_debt",
            "u_children_under18": "avg_children_under18",
        }.items():
            if source in group:
                values = pd.to_numeric(group[source], errors="coerce")
                profile[destination] = float(values.mean()) if values.notna().any() else None
        for source in ("u_gender", "u_employment_type", "u_education_level",
                       "u_income_kind", "u_segment"):
            if source in group:
                mode = group[source].dropna().mode()
                profile[f"most_common_{source.removeprefix('u_')}"] = (
                    str(mode.iloc[0]) if len(mode) else None)

        segment_total = float(group.monthly_spend.sum())
        category_profiles = []
        for cid in category_order:
            cid_text = str(cid)
            share_col = f"cat_share_{cid_text}"
            pooled_amount = float(spend_by_category.get((sid, cid), 0.0))
            mean_share = float(group[share_col].mean()) if share_col in group else None
            row = {
                "segment_id": sid,
                "category_id": cid,
                "category_name": cat_names[cid_text],
                "users_count": int(len(group)),
                "mean_individual_share": mean_share,
                "pooled_spend_share": pooled_amount / segment_total if segment_total else 0.0,
                "baseline_monthly_spend": pooled_amount,
            }
            category_rows.append(row)
            category_profiles.append(row)
        favorite = sorted(category_profiles, key=lambda r: r["pooled_spend_share"],
                          reverse=True)[:3]
        profile["favorite_categories"] = ", ".join(
            r["category_name"] for r in favorite if r["baseline_monthly_spend"] > 0)
        profile_rows.append(profile)

    profiles = pd.DataFrame(profile_rows)
    if len(profiles):
        active = profiles.loc[profiles.segment_id >= 0, "median_monthly_spend"]
        q1, q2 = (active.quantile(1 / 3), active.quantile(2 / 3)) if len(active) else (0, 0)
        def name(row: pd.Series) -> str:
            if row.segment_id == -1:
                return "Без покупок в 2024"
            level = ("Небольшой оборот" if row.median_monthly_spend <= q1 else
                     "Умеренный оборот" if row.median_monthly_spend <= q2 else
                     "Высокий оборот")
            favorite_name = row.favorite_categories.split(", ")[0] if row.favorite_categories else "разные категории"
            if favorite_name == "Не участвует в кэшбеке":
                favorite_name = "операции вне программы"
            return f"{level} · {favorite_name}"
        profiles["segment_name"] = profiles.apply(name, axis=1)
        repeated = profiles.duplicated("segment_name", keep=False) & profiles.segment_id.ge(0)
        profiles.loc[repeated, "segment_name"] = profiles.loc[repeated].apply(
            lambda row: f"{row.segment_name} · {row.avg_monthly_tx_count:.0f} покупок/мес",
            axis=1,
        )
        profiles = profiles[["segment_id", "segment_name"] +
                            [c for c in profiles if c not in {"segment_id", "segment_name"}]]
    category_profiles_df = pd.DataFrame(category_rows)
    if len(category_profiles_df) and len(profiles):
        category_profiles_df = category_profiles_df.merge(
            profiles[["segment_id", "segment_name"]], on="segment_id", how="left",
            validate="many_to_one")
        category_profiles_df = category_profiles_df[["segment_id", "segment_name"] +
            [c for c in category_profiles_df if c not in {"segment_id", "segment_name"}]]
    return profiles, category_profiles_df
