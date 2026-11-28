"""Build reproducible 2024 customer features and category spending baselines.

Only successful, positive purchases enter spending features. Successful negative
transactions are reported as refunds. Exact duplicate transaction rows are counted
once; every row belonging to a conflicting ``tx_id`` is quarantined.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


START = pd.Timestamp("2024-01-01")
END = pd.Timestamp("2025-01-01")
TRANSACTION_COLUMNS = (
    "tx_id", "user_id", "ts", "amount_rub", "error", "category_id", "channel"
)
INTERMEDIATE_COLUMNS = ("user_id", "ts", "amount_rub", "category_id", "channel")
OFFER_MARKERS = ("offer", "cashback", "treatment", "response", "uplift")
PROFILE_CATEGORICAL = (
    "gender", "income_kind", "employment_type", "education_level",
    "marital_status", "housing_type", "segment",
)


def _read_parquet(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Required source is missing: {path}")
    try:
        return pd.read_parquet(path, columns=columns)
    except Exception as exc:
        raise ValueError(f"Cannot read {path}: {exc}") from exc


def _require_columns(frame: pd.DataFrame, names: tuple[str, ...], path: Path) -> None:
    missing = sorted(set(names).difference(frame.columns))
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")


def _unique_dimension(frame: pd.DataFrame, key: str, name: str) -> tuple[pd.DataFrame, int]:
    if frame[key].isna().any():
        raise ValueError(f"{name} contains null {key}")
    duplicates = frame.duplicated(keep="first")
    exact_count = int(duplicates.sum())
    frame = frame.loc[~duplicates].copy()
    if frame[key].duplicated().any():
        raise ValueError(f"{name} contains conflicting duplicate {key} values")
    return frame, exact_count


def _date_mask(frame: pd.DataFrame) -> tuple[pd.Series, int, pd.Series]:
    try:
        dates = pd.to_datetime(frame["ts"], format="mixed", errors="coerce")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Cannot parse transaction timestamps: {exc}") from exc
    if not isinstance(dates.dtype, pd.DatetimeTZDtype) and not pd.api.types.is_datetime64_any_dtype(dates):
        raise ValueError("Mixed timezone transaction timestamps are unsupported")
    if isinstance(dates.dtype, pd.DatetimeTZDtype):
        dates = dates.dt.tz_localize(None)
    invalid = int(dates.isna().sum())
    return (dates >= START) & (dates < END), invalid, dates


def _raw_2024(data_dir: Path, users: pd.DataFrame, categories: pd.DataFrame,
              quality: dict) -> pd.DataFrame:
    path = data_dir / "transactions.parquet"
    # Full row content is needed to distinguish exact from conflicting tx_id duplicates.
    tx = _read_parquet(path)
    _require_columns(tx, TRANSACTION_COLUMNS, path)
    quality["transactions_input"] = int(len(tx))
    mask, invalid_dates, dates = _date_mask(tx)
    quality["invalid_timestamp_rows"] = invalid_dates
    tx = tx.loc[mask].copy()
    tx["ts"] = dates.loc[mask]
    quality["rows_in_2024_before_deduplication"] = int(len(tx))

    null_id = tx["tx_id"].isna()
    quality["null_tx_id_rows_excluded"] = int(null_id.sum())
    tx = tx.loc[~null_id].copy()

    # Cashback and offer fields are not purchase behavior. Differences in them
    # must not affect 2024 features, including the duplicate decision.
    comparison_columns = [
        c for c in tx.columns
        if c != "cashback_rub" and not any(marker in c.lower() for marker in OFFER_MARKERS)
    ]
    # A repeated ID with conflicting purchase content is ambiguous. Exclude
    # the entire group rather than arbitrarily choosing its first occurrence.
    repeated = tx["tx_id"].duplicated(keep=False)
    duplicate_rows = tx.loc[repeated]
    exact_ids = duplicate_rows.groupby("tx_id", sort=False, dropna=False).filter(
        lambda group: len(group.drop_duplicates(subset=comparison_columns)) == 1
    )["tx_id"].unique()
    conflicting = repeated & ~tx["tx_id"].isin(exact_ids)
    quality["conflicting_tx_id_groups_excluded"] = int(tx.loc[conflicting, "tx_id"].nunique())
    quality["conflicting_tx_id_rows_excluded"] = int(conflicting.sum())
    tx = tx.loc[~conflicting].copy()
    exact_extra = tx.duplicated(subset=["tx_id"], keep="first")
    quality["exact_duplicate_tx_rows_excluded"] = int(exact_extra.sum())
    tx = tx.loc[~exact_extra, list(TRANSACTION_COLUMNS)].copy()

    failed = tx["error"].notna() & tx["error"].astype("string").str.strip().ne("").fillna(False)
    quality["failed_transaction_rows_excluded"] = int(failed.sum())
    tx = tx.loc[~failed].copy()
    return _clean_2024(tx, users, categories, quality)


def _clean_2024(tx: pd.DataFrame, users: pd.DataFrame, categories: pd.DataFrame,
                quality: dict) -> pd.DataFrame:
    amount = pd.to_numeric(tx["amount_rub"], errors="coerce")
    finite = np.isfinite(amount.to_numpy(dtype=float, na_value=np.nan))
    quality["invalid_amount_rows_excluded"] = int((~finite).sum())
    tx = tx.loc[finite].copy()
    tx["amount_rub"] = amount.loc[finite].astype(float)
    known_user = tx["user_id"].isin(users["user_id"])
    quality["unknown_user_rows_excluded"] = int((~known_user).sum())
    tx = tx.loc[known_user].copy()
    zero = tx["amount_rub"].eq(0)
    quality["zero_amount_rows_excluded"] = int(zero.sum())
    tx = tx.loc[~zero].copy()
    positive = tx["amount_rub"].gt(0)
    valid_category = tx["category_id"].isin(categories["category_id"])
    bad_category = positive & ~valid_category
    quality["positive_rows_with_invalid_category_excluded"] = int(bad_category.sum())
    tx = tx.loc[~bad_category].copy()
    quality["successful_purchase_rows_2024"] = int(tx["amount_rub"].gt(0).sum())
    quality["successful_refund_rows_2024"] = int(tx["amount_rub"].lt(0).sum())
    return tx


def _verified_intermediate(data_dir: Path, raw: pd.DataFrame, users: pd.DataFrame,
                           categories: pd.DataFrame, quality: dict) -> pd.DataFrame:
    path = data_dir / "dataset_without_offer.parquet"
    candidate = _read_parquet(path)
    _require_columns(candidate, INTERMEDIATE_COLUMNS, path)
    forbidden = [c for c in candidate.columns if any(marker in c.lower() for marker in OFFER_MARKERS)]
    if forbidden:
        raise ValueError(
            f"Unsafe intermediate {path}: offer/response columns are present: {forbidden}"
        )
    mask, invalid, dates = _date_mask(candidate)
    if invalid:
        raise ValueError(f"Unsafe intermediate {path}: {invalid} invalid timestamps")
    candidate = candidate.loc[mask].copy()
    candidate["ts"] = dates.loc[mask]
    if "error" in candidate:
        failed = candidate["error"].notna() & candidate["error"].astype("string").str.strip().ne("").fillna(False)
        if failed.any():
            raise ValueError(f"Unsafe intermediate {path}: failed transactions are present")
    if "tx_id" in candidate and candidate["tx_id"].isna().any():
        raise ValueError(f"Unsafe intermediate {path}: null tx_id values are present")

    # The published intermediate has no trustworthy lineage manifest.  Compare
    # every feature-driving 2024 row with the independently cleaned raw source.
    # This also catches rows omitted by an offer split and duplicate operations.
    cols = list(INTERMEDIATE_COLUMNS)
    def fingerprints(frame: pd.DataFrame) -> np.ndarray:
        view = frame.loc[:, cols].copy()
        view["amount_rub"] = pd.to_numeric(view["amount_rub"], errors="coerce")
        view["channel"] = view["channel"].astype("string").str.strip().str.casefold()
        return np.sort(pd.util.hash_pandas_object(view, index=False).to_numpy())
    if not np.array_equal(fingerprints(raw), fingerprints(candidate)):
        raise ValueError(
            f"Unsafe intermediate {path}: 2024 transaction content does not match cleaned raw source"
        )
    quality["intermediate_provenance"] = "verified_against_cleaned_raw_2024_rows"
    # Raw records retain the audited duplicate and error policy.  A verified
    # projection is equivalent for feature building, so return the audited rows.
    return raw


def build_client_features(data_dir: Path, source: str = "raw") -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return (customer features, dense user/category baseline, quality report).

    ``source='intermediate'`` requires a safe schema and row-level verification
    against cleaned raw 2024 transactions; unverifiable files are rejected.
    Monetary outputs are untransformed RUB amounts.  Profile fields are prefixed
    ``u_`` and must be used only for reporting, never for model fitting.
    """
    if source not in {"raw", "intermediate"}:
        raise ValueError("source must be 'raw' or 'intermediate'")
    data_dir = Path(data_dir)
    user_path, category_path = data_dir / "users.parquet", data_dir / "categories.parquet"
    users = _read_parquet(user_path)
    categories = _read_parquet(category_path)
    _require_columns(users, ("user_id",), user_path)
    _require_columns(categories, ("category_id",), category_path)
    users, duplicate_users = _unique_dimension(users, "user_id", "users")
    categories, duplicate_categories = _unique_dimension(categories, "category_id", "categories")
    if categories.empty:
        raise ValueError("categories contains no category_id values")
    quality: dict = {
        "source": source,
        "window_start_inclusive": "2024-01-01",
        "window_end_exclusive": "2025-01-01",
        "users_count": int(len(users)),
        "categories_count": int(len(categories)),
        "exact_duplicate_user_rows_excluded": duplicate_users,
        "exact_duplicate_category_rows_excluded": duplicate_categories,
        "duplicate_tx_policy": "drop repeated tx_id with identical purchase content (ignoring cashback/offer fields); exclude every row of conflicting tx_id groups",
        "purchase_policy": "successful finite positive amount, known user and category",
        "refund_policy": "successful finite negative amount, known user; amount reported by absolute value",
        "stability_definition": "1 / (1 + population_std(monthly_spend_12) / mean(monthly_spend_12)); zero if no purchases",
        "refund_share_definition": "refund_count / (transaction_count + refund_count)",
    }
    normalized_counts = {}
    for column in PROFILE_CATEGORICAL:
        if column not in users:
            continue
        before = users[column].astype("string")
        normalized = before.str.replace("\u00a0", " ", regex=False).str.strip().str.lower()
        if column == "gender":
            normalized = normalized.replace({"f": "female", "m": "male"}).str.title()
        normalized_counts[column] = int((before.notna() & before.ne(normalized)).sum())
        users[column] = normalized
    quality["normalized_profile_value_counts"] = normalized_counts
    raw = _raw_2024(data_dir, users, categories, quality)
    tx = raw if source == "raw" else _verified_intermediate(data_dir, raw, users, categories, quality)
    purchase = tx.loc[tx["amount_rub"].gt(0)].copy()
    refund = tx.loc[tx["amount_rub"].lt(0)].copy()
    purchase["month_number"] = purchase["ts"].dt.month
    purchase["channel_normalized"] = purchase["channel"].astype("string").str.strip().str.casefold()
    quality["unrecognized_purchase_channel_rows"] = int(
        (~purchase["channel_normalized"].isin(["online", "nfc", "chip"])).sum()
    )

    ids = users[["user_id"]].copy().sort_values("user_id").reset_index(drop=True)
    profiles = users.rename(columns={c: f"u_{c}" for c in users if c != "user_id"})
    features = ids.merge(profiles, on="user_id", how="left", validate="one_to_one")
    totals = purchase.groupby("user_id", sort=False).agg(
        annual_spend=("amount_rub", "sum"), transaction_count=("amount_rub", "size"),
        active_months=("month_number", "nunique")
    ).reset_index()
    channels = purchase.groupby("user_id", sort=False)["channel_normalized"].agg(
        online_count=lambda s: int(s.eq("online").sum()),
        nfc_count=lambda s: int(s.eq("nfc").sum()),
    ).reset_index()
    refunds = refund.groupby("user_id", sort=False).agg(
        refund_count=("amount_rub", "size"),
        refund_amount=("amount_rub", lambda s: float(-s.sum())),
    ).reset_index()
    features = features.merge(totals, on="user_id", how="left", validate="one_to_one")
    features = features.merge(channels, on="user_id", how="left", validate="one_to_one")
    features = features.merge(refunds, on="user_id", how="left", validate="one_to_one")
    for col in ("annual_spend", "transaction_count", "active_months", "online_count",
                "nfc_count", "refund_count", "refund_amount"):
        features[col] = features[col].fillna(0)
    for col in ("transaction_count", "active_months", "online_count", "nfc_count", "refund_count"):
        features[col] = features[col].astype("int64")
    features["monthly_spend"] = features["annual_spend"] / 12.0
    features["monthly_tx_count"] = features["transaction_count"] / 12.0
    features["average_check"] = np.divide(
        features["annual_spend"], features["transaction_count"],
        out=np.zeros(len(features), dtype=float), where=features["transaction_count"].to_numpy() > 0,
    )
    features["active_month_share"] = features["active_months"] / 12.0
    for share, count in (("online_share", "online_count"), ("nfc_share", "nfc_count")):
        features[share] = np.divide(
            features[count], features["transaction_count"],
            out=np.zeros(len(features), dtype=float), where=features["transaction_count"].to_numpy() > 0,
        )
    features["refund_share"] = np.divide(
        features["refund_count"], features["transaction_count"] + features["refund_count"],
        out=np.zeros(len(features), dtype=float),
        where=(features["transaction_count"] + features["refund_count"]).to_numpy() > 0,
    )
    features = features.drop(columns=["online_count", "nfc_count"])

    month_grid = pd.MultiIndex.from_product([ids["user_id"], range(1, 13)], names=["user_id", "month_number"])
    monthly = purchase.groupby(["user_id", "month_number"])["amount_rub"].sum().reindex(month_grid, fill_value=0)
    monthly_array = monthly.to_numpy(dtype=float).reshape(len(ids), 12)
    mean = monthly_array.mean(axis=1)
    cv = np.divide(monthly_array.std(axis=1, ddof=0), mean,
                   out=np.zeros(len(ids), dtype=float), where=mean > 0)
    stability = np.where(mean > 0, 1.0 / (1.0 + cv), 0.0)
    features["spend_stability"] = stability

    category_ids = categories["category_id"].sort_values().tolist()
    baseline_index = pd.MultiIndex.from_product(
        [ids["user_id"], category_ids], names=["user_id", "category_id"]
    )
    grouped = purchase.groupby(["user_id", "category_id"])["amount_rub"].agg(["sum", "size"])
    grouped = grouped.reindex(baseline_index, fill_value=0).reset_index()
    baseline = grouped.rename(columns={"sum": "spend_2024", "size": "n_purchases_2024"})
    baseline["n_purchases_2024"] = baseline["n_purchases_2024"].astype("int64")
    baseline["baseline_monthly_spend"] = baseline["spend_2024"] / 12.0
    baseline = baseline[["user_id", "category_id", "baseline_monthly_spend",
                         "spend_2024", "n_purchases_2024"]]
    category_spend = baseline.pivot(index="user_id", columns="category_id", values="spend_2024")
    category_spend = category_spend.reindex(ids["user_id"]).fillna(0)
    annual = features.set_index("user_id")["annual_spend"].reindex(category_spend.index)
    shares = category_spend.div(annual.where(annual > 0), axis=0).fillna(0)
    shares.columns = [f"cat_share_{cid}" for cid in shares.columns]
    features = features.merge(shares.reset_index(), on="user_id", how="left", validate="one_to_one")
    top = category_spend.idxmax(axis=1).where(annual > 0)
    features["top_category_id"] = features["user_id"].map(top)
    if pd.api.types.is_integer_dtype(categories["category_id"].dtype):
        features["top_category_id"] = features["top_category_id"].astype("Int64")

    quality["users_without_positive_purchases_2024"] = int(features["transaction_count"].eq(0).sum())
    quality["annual_positive_spend_rub"] = float(features["annual_spend"].sum())
    quality["annual_refund_amount_rub"] = float(features["refund_amount"].sum())
    quality["baseline_rows"] = int(len(baseline))
    return features, baseline, quality
