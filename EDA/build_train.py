"""Собирает train-датасет для кластеризации клиентов: одна строка = клиент.

Источники:
    data/users.parquet              — профиль клиента (пол, возраст, доход, ...);
    data/dataset_filtered.parquet   — всё поведение 2024-01..2025-09 (траты, чеки, каналы,
                                      категории, возвраты);
    data/offer_effect.parquet       — реакция на акции по парам клиент x категория;
    data/categories.parquet         — slug'и категорий для имён колонок.

Колонки сгруппированы префиксами, чтобы кластеризатор мог брать нужные блоки:
    поведение   spend_total, n_tx_total, avg_check_total, ..., share_<category>
    профиль     age, income_rub_year, ..., gender, education_level, ...
    акции       n_offer_categories, median_adjusted_uplift, share_increase, ...

Пропуски не заполняются: train хранит сырые значения, импутация — в cluster_clients.py.

Запуск:
    python build_train.py
    python build_train.py --out ../data/train.parquet
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import polars as pl

from filter_dataset import NORMALIZE
from horizon import drop_evaluation

# Скрипты лежат в EDA/, данные — в ../data. Пути не зависят от текущей папки.
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

# Колонки профиля, которые переносим из users.parquet под короткими именами.
USER_COLUMNS = {
    "gender": "gender",
    "age_at_window_end": "age",
    "income_rub_year": "income_rub_year",
    "income_kind": "income_kind",
    "total_debt_rub": "total_debt_rub",
    "num_cards": "num_cards",
    "employment_type": "employment_type",
    "education_level": "education_level",
    "marital_status": "marital_status",
    "children_under18": "children_under18",
    "real_estate_count": "real_estate_count",
    "housing_type": "housing_type",
    "has_dacha": "has_dacha",
    "has_car": "has_car",
    "has_pet": "has_pet",
    "client_since_year": "client_since_year",
    "is_salary_client": "is_salary_client",
    "has_deposit": "has_deposit",
    "segment": "segment",
    "uses_app": "uses_app",
    "push_opt_in": "push_opt_in",
    "credit_score": "credit_score",
}

CATEGORICAL_COLUMNS = (
    "gender",
    "income_kind",
    "employment_type",
    "education_level",
    "marital_status",
    "housing_type",
    "segment",
)


def normalize_users(users: pl.DataFrame) -> pl.DataFrame:
    """Приводит варианты написания к каноническим значениям (как filter_dataset.py)."""
    exprs = []
    for col, mapping in NORMALIZE.items():
        if col not in users.columns:
            continue
        exprs.append(
            pl.col(col)
            .cast(pl.String)
            .str.replace_all("\u00a0", " ")
            .str.strip_chars()
            .str.to_lowercase()
            .replace(mapping)
            .alias(col)
        )
    return users.with_columns(exprs)


def build_behavior(tx: pl.LazyFrame) -> tuple[pl.LazyFrame, list[str]]:
    """Поведение клиента по успешным покупкам + отдельно возвраты."""
    valid = tx.filter(pl.col("amount_rub") > 0)

    totals = valid.group_by("user_id").agg(
        pl.len().alias("n_tx_total"),
        pl.col("amount_rub").sum().alias("spend_total"),
        pl.col("amount_rub").mean().alias("avg_check_total"),
        pl.col("amount_rub").std().alias("check_std_total"),
        pl.col("month").n_unique().alias("active_months"),
        (pl.col("channel") == "Online").mean().alias("share_online"),
        (pl.col("channel") == "NFC").mean().alias("share_nfc"),
        pl.col("merchant_city").n_unique().alias("n_cities"),
    )

    refunds = tx.group_by("user_id").agg(
        pl.col("is_refund").sum().alias("n_refunds"),
        pl.len().alias("n_rows"),
    )

    categories = pl.read_parquet(DATA_DIR / "categories.parquet").sort("category_id")
    slug_by_id = dict(categories.select("category_id", "slug").rows())
    share_cols: list[str] = []
    share_exprs: list[pl.Expr] = []
    for cid, slug in slug_by_id.items():
        share_cols.append(f"share_{slug}")
        share_exprs.append(
            (
                pl.when(pl.col("category_id") == cid)
                .then(pl.col("amount_rub"))
                .otherwise(0.0)
                .sum()
                / pl.col("amount_rub").sum()
            ).alias(f"share_{slug}")
        )

    per_category = valid.group_by("user_id").agg(share_exprs)

    out = (
        totals.join(per_category, on="user_id", how="left")
        .join(refunds, on="user_id", how="left")
        .with_columns(
            (pl.col("spend_total") / pl.col("active_months")).alias("spend_per_month"),
            (pl.col("n_tx_total") / pl.col("active_months")).alias("tx_per_month"),
            (pl.col("n_refunds") / pl.col("n_rows")).alias("refund_share"),
        )
        .drop("n_rows")
    )
    return out, share_cols


def build_offers() -> pl.LazyFrame:
    """Сворачивает 11 тыс. пар клиент x категория в одну строку на клиента."""
    return (
        pl.scan_parquet(DATA_DIR / "offer_effect.parquet")
        .group_by("user_id")
        .agg(
            pl.len().alias("n_offer_categories"),
            pl.col("n_offer_months").sum().alias("n_offer_months_total"),
           
        )
    )


def add_top_category(df: pl.LazyFrame, share_cols: list[str]) -> pl.LazyFrame:
    slugs = [c.removeprefix("share_") for c in share_cols]
    mapping = {i: s for i, s in enumerate(slugs)}
    return (
        df.with_columns(pl.concat_list([pl.col(c) for c in share_cols]).list.arg_max().alias("_top_idx"))
        .with_columns(
            pl.when(pl.col("spend_total") > 0)
            .then(pl.col("_top_idx").replace_strict(mapping, return_dtype=pl.String))
            .otherwise(None)
            .alias("top_category")
        )
        .drop("_top_idx")
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, default=DATA_DIR / "train.parquet")
    parser.add_argument("--compression", default="zstd")
    args = parser.parse_args()

    started = time.perf_counter()

    users = normalize_users(pl.read_parquet(DATA_DIR / "users.parquet"))
    users = users.select(
        pl.col("user_id"),
        *(pl.col(src).alias(dst) for src, dst in USER_COLUMNS.items()),
    )

    # 2025-10..2025-12 — горизонт оценки, в train не попадает.
    tx = drop_evaluation(pl.scan_parquet(DATA_DIR / "dataset_filtered.parquet"))
    behavior, share_cols = build_behavior(tx)
    offers = build_offers()

    train = (
        users.lazy()
        .join(behavior, on="user_id", how="left")
        .join(offers, on="user_id", how="left")
        .with_columns(
            pl.col("has_offer").fill_null(0),
            (2025 - pl.col("client_since_year")).alias("tenure_years"),
            # клиенты без покупок: нули, а не пропуски
            *[pl.col(c).fill_null(0) for c in (
                "n_tx_total", "spend_total", "active_months", "n_refunds",
                "spend_per_month", "tx_per_month", "refund_share",
                "share_online", "share_nfc", "n_cities",
                *share_cols,
            )],
        )
    )
    train = add_top_category(train, share_cols)
    train = train.sort("user_id")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    train.sink_parquet(args.out, compression=args.compression, mkdir=True)

    result = pl.read_parquet(args.out)
    cols = result.columns
    groups = {
        "профиль": [c for c in cols if c in USER_COLUMNS.values()] + ["tenure_years"],
        "поведение": [c for c in cols if c in {
            "n_tx_total", "spend_total", "avg_check_total", "check_std_total",
            "active_months", "share_online", "share_nfc", "n_cities",
            "n_refunds", "refund_share", "spend_per_month", "tx_per_month",
            "top_category",
        }] + share_cols,
        "акции": [c for c in cols if c in {
            "has_offer", "n_offer_categories", "n_offer_months_total", "avg_offer_rate",
            "median_adjusted_uplift", "mean_adjusted_uplift", "share_increase",
            "share_decrease", "total_extra_spend_monthly", "total_cashback_monthly",
            "extra_spend_per_cashback",
        }],
    }
    assigned = {c for group in groups.values() for c in group}
    groups["ключ"] = [c for c in cols if c not in assigned]

    print(f"{args.out} | строк: {result.height:,} | колонок: {len(cols)} "
          f"| {args.out.stat().st_size / 1024**2:.2f} МБ | {time.perf_counter() - started:.1f} с")
    for name, group in groups.items():
        print(f"  {name:11} {len(group):3}  {', '.join(group[:6])}{' ...' if len(group) > 6 else ''}")

    print("\nпропуски по блокам:")
    for name, group in groups.items():
        if name == "ключ":
            continue
        nulls = result.select([pl.col(c).null_count() for c in group]).row(0)
        total = sum(nulls)
        top = sorted(zip(group, nulls), key=lambda x: -x[1])[:3]
        top = [f"{c}={n:,}" for c, n in top if n]
        print(f"  {name:11} всего {total:,}" + (f"  ({', '.join(top)})" if top else ""))

    print("\nтраты, ₽:")
    print(result.select(
        pl.col("spend_total").min().alias("min"),
        pl.col("spend_total").median().alias("median"),
        pl.col("spend_total").mean().alias("mean"),
        pl.col("spend_total").max().alias("max"),
    ))
    print("\nтоп категорий по числу клиентов:")
    print(
        result.group_by("top_category").agg(pl.len().alias("клиентов"))
        .sort("клиентов", descending=True).head(8)
    )
    print(f"\nс акциями: {result['has_offer'].sum():,} из {result.height:,} клиентов")


if __name__ == "__main__":
    main()
