"""Считает агрегаты клиентов «до акции» и «в период акции» и оценивает эффект.

Три выхода:
    clients_before.parquet — 2024 год (акций не было): клиент x категория,
                             среднемесячные траты и число операций;
    clients_after.parquet  — только месяцы 2025 года, когда у клиента была акция
                             в этой категории, те же метрики + ставка и кешбэк;
    offer_effect.parquet   — before + after + дельта, uplift и control-adjusted
                             эффект (difference-in-differences): насколько траты
                             изменились сверх обычного роста категории.

Контроль строится по клиентам без акции в этой категории в тот же месяц:
для каждой категории и календарного месяца считается рост средних трат
2025 vs 2024, и ожидаемые траты клиента = его траты 2024 в те же месяцы * рост.

Запуск:
    python offer_effect.py
    python offer_effect.py --input ../data/dataset_filtered.parquet --out-dir ../data
"""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

# Скрипты лежат в EDA/, данные — в ../data. Пути не зависят от текущей папки.
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

# 2024 — история, 2025-01..09 — кампании. 2025-10..12 — горизонт оценки:
# данных за него нет, кэшбэк считаем сами, поэтому в панель он не входит.
MONTHS = [f"2024-{m:02d}" for m in range(1, 13)] + [f"2025-{m:02d}" for m in range(1, 10)]
FLAT_THRESHOLD = 0.05  # +-5% считаем «без изменений»


def build_panel(tx_path: Path) -> pl.LazyFrame:
    """Полная сетка клиент x eligible-категория x месяц, пропуски = 0."""
    tx = pl.scan_parquet(tx_path).filter(
        (pl.col("amount_rub") > 0) & pl.col("month").is_in(MONTHS)
    )
    panel = tx.group_by(["user_id", "category_id", "month"]).agg(
        pl.len().alias("n_tx"),
        pl.col("amount_rub").sum().alias("spend"),
        pl.col("cashback_rub").sum().alias("cashback"),
    )

    users = pl.scan_parquet(DATA_DIR / "users.parquet").select("user_id").unique()
    cats = (
        pl.scan_parquet(DATA_DIR / "categories.parquet")
        .filter(pl.col("eligible") == 1)
        .select("category_id")
    )
    months = pl.LazyFrame({"month": MONTHS})

    grid = users.join(cats, how="cross").join(months, how="cross")
    return grid.join(panel, on=["user_id", "category_id", "month"], how="left").with_columns(
        pl.col("n_tx").fill_null(0),
        pl.col("spend").fill_null(0.0),
        pl.col("cashback").fill_null(0.0),
    )


def build_before(panel: pl.LazyFrame) -> pl.LazyFrame:
    base = panel.filter(pl.col("month").str.starts_with("2024"))
    return (
        base.group_by(["user_id", "category_id"])
        .agg(
            pl.col("spend").sum().alias("spend_2024"),
            pl.col("n_tx").sum().alias("n_tx_2024"),
            (pl.col("spend") > 0).sum().alias("active_months_2024"),
        )
        .with_columns(
            (pl.col("spend_2024") / 12).alias("before_spend_monthly"),
            (pl.col("n_tx_2024") / 12).alias("before_n_tx_monthly"),
        )
        .with_columns(
            pl.when(pl.col("n_tx_2024") > 0)
            .then(pl.col("spend_2024") / pl.col("n_tx_2024"))
            .otherwise(0.0)
            .alias("before_avg_check")
        )
        .select(
            "user_id",
            "category_id",
            "before_spend_monthly",
            "before_n_tx_monthly",
            "before_avg_check",
            "active_months_2024",
        )
    )


def build_after(panel: pl.LazyFrame, offers: pl.LazyFrame) -> pl.LazyFrame:
    joined = panel.join(offers, on=["user_id", "category_id", "month"], how="inner")
    return (
        joined.group_by(["user_id", "category_id"])
        .agg(
            pl.len().alias("n_offer_months"),
            pl.col("spend").sum().alias("spend_offer"),
            pl.col("n_tx").sum().alias("n_tx_offer"),
            pl.col("cashback").sum().alias("cashback_offer"),
            pl.col("rate_pct").mean().alias("rate_pct"),
            (pl.col("spend") > 0).sum().alias("active_months_offer"),
        )
        .with_columns(
            (pl.col("spend_offer") / pl.col("n_offer_months")).alias("after_spend_monthly"),
            (pl.col("n_tx_offer") / pl.col("n_offer_months")).alias("after_n_tx_monthly"),
            (pl.col("cashback_offer") / pl.col("n_offer_months")).alias("after_cashback_monthly"),
        )
        .with_columns(
            pl.when(pl.col("n_tx_offer") > 0)
            .then(pl.col("spend_offer") / pl.col("n_tx_offer"))
            .otherwise(0.0)
            .alias("after_avg_check")
        )
        .select(
            "user_id",
            "category_id",
            "n_offer_months",
            "rate_pct",
            "after_spend_monthly",
            "after_n_tx_monthly",
            "after_avg_check",
            "after_cashback_monthly",
            "active_months_offer",
        )
    )


def control_growth(panel: pl.LazyFrame, offers: pl.LazyFrame) -> pl.LazyFrame:
    """Рост средних трат 2025 vs 2024 по категории и календарному месяцу у клиентов без акции."""
    ctrl = (
        panel.join(offers, on=["user_id", "category_id", "month"], how="left")
        .filter(pl.col("rate_pct").is_null())
        .with_columns(
            pl.col("month").str.slice(0, 4).alias("year"),
            pl.col("month").str.slice(5, 2).alias("cal_month"),
        )
    )
    g = ctrl.group_by(["category_id", "cal_month"]).agg(
        pl.col("spend").filter(pl.col("year") == "2024").mean().alias("mean_2024"),
        pl.col("spend").filter(pl.col("year") == "2025").mean().alias("mean_2025"),
    )
    return g.with_columns(
        pl.when(pl.col("mean_2024") > 0)
        .then(pl.col("mean_2025") / pl.col("mean_2024"))
        .otherwise(1.0)
        .alias("growth")
    ).select("category_id", "cal_month", "growth")


def build_effect(
    panel: pl.LazyFrame, offers: pl.LazyFrame, before: pl.LazyFrame, after: pl.LazyFrame
) -> pl.LazyFrame:
    growth = control_growth(panel, offers)

    # Ожидаемые траты: траты 2024 в те же календарные месяцы, умноженные на рост категории.
    offers_cal = offers.with_columns(pl.col("month").str.slice(5, 2).alias("cal_month"))
    baseline = (
        panel.filter(pl.col("month").str.starts_with("2024"))
        .with_columns(pl.col("month").str.slice(5, 2).alias("cal_month"))
        .join(
            offers_cal.select("user_id", "category_id", "cal_month"),
            on=["user_id", "category_id", "cal_month"],
            how="inner",
        )
        .join(growth, on=["category_id", "cal_month"], how="left")
        .group_by(["user_id", "category_id"])
        .agg((pl.col("spend") * pl.col("growth")).mean().alias("expected_spend_monthly"))
    )

    cats = pl.scan_parquet(DATA_DIR / "categories.parquet").select("category_id", "slug", "name")

    return (
        after.join(before, on=["user_id", "category_id"], how="inner")
        .join(baseline, on=["user_id", "category_id"], how="left")
        .join(cats, on="category_id", how="left")
        .with_columns(
            (pl.col("after_spend_monthly") - pl.col("before_spend_monthly")).alias(
                "delta_spend_monthly"
            ),
            pl.when(pl.col("before_spend_monthly") > 0)
            .then(pl.col("after_spend_monthly") / pl.col("before_spend_monthly") - 1)
            .otherwise(None)
            .alias("uplift_pct"),
            (pl.col("after_spend_monthly") - pl.col("expected_spend_monthly")).alias(
                "delta_adjusted_monthly"
            ),
            pl.when(pl.col("expected_spend_monthly") > 0)
            .then(pl.col("after_spend_monthly") / pl.col("expected_spend_monthly") - 1)
            .otherwise(None)
            .alias("adjusted_uplift_pct"),
        )
        .with_columns(
            pl.when(pl.col("after_cashback_monthly") > 0)
            .then(pl.col("delta_spend_monthly") / pl.col("after_cashback_monthly"))
            .otherwise(None)
            .alias("extra_spend_per_cashback"),
            pl.when(pl.col("adjusted_uplift_pct").is_null())
            .then(pl.lit("no_baseline"))
            .when(pl.col("adjusted_uplift_pct") > FLAT_THRESHOLD)
            .then(pl.lit("increase"))
            .when(pl.col("adjusted_uplift_pct") < -FLAT_THRESHOLD)
            .then(pl.lit("decrease"))
            .otherwise(pl.lit("flat"))
            .alias("direction"),
        )
        .select(
            "user_id",
            "category_id",
            "slug",
            "name",
            "rate_pct",
            "n_offer_months",
            "before_spend_monthly",
            "after_spend_monthly",
            "expected_spend_monthly",
            "delta_spend_monthly",
            "delta_adjusted_monthly",
            "uplift_pct",
            "adjusted_uplift_pct",
            "direction",
            "before_n_tx_monthly",
            "after_n_tx_monthly",
            "before_avg_check",
            "after_avg_check",
            "after_cashback_monthly",
            "extra_spend_per_cashback",
        )
        .sort(["adjusted_uplift_pct"], descending=True, nulls_last=True)
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--input", type=Path, default=DATA_DIR / "dataset_filtered.parquet")
    parser.add_argument("--out-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--compression", default="zstd")
    args = parser.parse_args()

    if not args.input.exists():
        parser.error(f"нет файла: {args.input}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    panel = build_panel(args.input)
    offers = pl.scan_parquet(DATA_DIR / "offers_log.parquet")
    before = build_before(panel)
    after = build_after(panel, offers)
    effect = build_effect(panel, offers, before, after)

    paths = {
        "before": args.out_dir / "clients_before.parquet",
        "after": args.out_dir / "clients_after.parquet",
        "effect": args.out_dir / "offer_effect.parquet",
        "summary": args.out_dir / "offer_effect_by_category.parquet",
    }

    summary = (
        effect.group_by(["category_id", "slug", "name"])
        .agg(
            pl.len().alias("n_pairs"),
            pl.col("rate_pct").mean().alias("avg_rate"),
            pl.col("adjusted_uplift_pct").median().alias("median_uplift"),
            pl.col("adjusted_uplift_pct").mean().alias("mean_uplift"),
            (pl.col("direction") == "increase").mean().alias("share_increase"),
            (pl.col("direction") == "decrease").mean().alias("share_decrease"),
            pl.col("delta_adjusted_monthly").sum().alias("total_extra_spend_monthly"),
            pl.col("after_cashback_monthly").sum().alias("total_cashback_monthly"),
        )
        .with_columns(
            pl.when(pl.col("total_cashback_monthly") > 0)
            .then(pl.col("total_extra_spend_monthly") / pl.col("total_cashback_monthly"))
            .otherwise(None)
            .alias("extra_spend_per_cashback")
        )
        .sort("median_uplift", descending=True)
    )

    for name, lf in (
        ("before", before),
        ("after", after),
        ("effect", effect),
        ("summary", summary),
    ):
        lf.sink_parquet(paths[name], compression=args.compression, mkdir=True)
        print(f"{name:7} -> {paths[name]}")

    b = pl.scan_parquet(paths["before"])
    a = pl.scan_parquet(paths["after"])
    e = pl.scan_parquet(paths["effect"])

    print(
        f"\nbefore: {b.select(pl.len()).collect().item():,} строк, "
        f"{b.select(pl.col('user_id').n_unique()).collect().item()} клиентов"
    )
    print(
        f"after:  {a.select(pl.len()).collect().item():,} пар клиент-категория, "
        f"{a.select(pl.col('user_id').n_unique()).collect().item()} клиентов"
    )
    print(
        f"effect: {e.select(pl.len()).collect().item():,} строк, "
        f"{e.select(pl.col('user_id').n_unique()).collect().item()} клиентов"
    )

    dist = e.group_by("direction").agg(pl.len().alias("n")).sort("n", descending=True).collect()
    total = dist["n"].sum()
    print("\nнаправление эффекта (adjusted, порог +-5%):")
    for row in dist.iter_rows(named=True):
        print(f"  {row['direction']:9} {row['n']:6,}  {100 * row['n'] / total:5.1f}%")

    med = e.select(
        pl.col("adjusted_uplift_pct").median().alias("median"),
        pl.col("adjusted_uplift_pct").mean().alias("mean"),
    ).collect().row(0)
    print(f"\nuplift: медиана {med[0]:+.1%}, среднее {med[1]:+.1%} (среднее тянет хвост)")

    s = pl.scan_parquet(paths["summary"]).filter(pl.col("n_pairs") >= 100).collect()
    print("\nкатегории по медианному uplift:")
    for row in s.head(5).iter_rows(named=True):
        print(f"  {row['slug']:14} {row['median_uplift']:+7.1%}  {row['n_pairs']:4} пар")
    print("  ...")
    for row in s.tail(3).iter_rows(named=True):
        print(f"  {row['slug']:14} {row['median_uplift']:+7.1%}  {row['n_pairs']:4} пар")


if __name__ == "__main__":
    main()
