"""Агрегирует транзакции по клиентам с разбиением по категориям.

Два формата выхода:
    long (по умолчанию) — строка = клиент x категория, в каждой строке есть
                          и метрики категории, и итоги клиента (spend_total и т.д.);
    wide                — строка = клиент, отдельные колонки на каждую категорию
                          (spend_supermarkets, n_tx_supermarkets, ...).

Запуск:
    python agg_data.py
    python agg_data.py --format wide
    python agg_data.py --input ../data/dataset_without_offer.parquet --out ../data/clients_baseline.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from horizon import drop_evaluation

# Скрипты лежат в EDA/, данные — в ../data. Пути не зависят от текущей папки.
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"


def totals_exprs() -> list[pl.Expr]:
    return [
        pl.len().alias("n_tx_total"),
        pl.col("amount_rub").sum().alias("spend_total"),
        pl.col("amount_rub").mean().alias("avg_check_total"),
        pl.col("amount_rub").std().alias("check_std_total"),
        pl.col("month").n_unique().alias("active_months"),
        (pl.col("channel") == "Online").mean().alias("share_online"),
        (pl.col("channel") == "NFC").mean().alias("share_nfc"),
        pl.col("merchant_city").n_unique().alias("n_cities"),
    ]


def load_categories(path: Path) -> pl.LazyFrame | None:
    if not path.exists():
        return None
    return pl.scan_parquet(path).select("category_id", "slug", "name")


def build_long(base: pl.LazyFrame, cats: pl.LazyFrame | None) -> pl.LazyFrame:
    per_category = base.group_by(["user_id", "category_id"]).agg(
        pl.len().alias("n_tx"),
        pl.col("amount_rub").sum().alias("spend"),
        pl.col("amount_rub").mean().alias("avg_check"),
        pl.col("amount_rub").std().alias("check_std"),
        pl.col("month").n_unique().alias("active_months"),
    )
    out = per_category.join(base.group_by("user_id").agg(totals_exprs()), on="user_id")
    out = out.with_columns(
        (pl.col("spend") / pl.col("spend_total")).alias("share_spend"),
        (pl.col("n_tx") / pl.col("n_tx_total")).alias("share_tx"),
    ).with_columns(
        pl.col("share_spend")
        .rank("ordinal", descending=True)
        .over("user_id")
        .cast(pl.Int16)
        .alias("category_rank")
    )
    if cats is not None:
        out = out.join(cats, on="category_id", how="left")
    return out.sort(["user_id", "category_rank"])


def build_wide(base: pl.LazyFrame, cats: pl.LazyFrame | None) -> pl.LazyFrame:
    category_ids = base.select("category_id").unique().collect().to_series().sort().to_list()
    slug = {}
    if cats is not None:
        slug = dict(cats.select("category_id", "slug").collect().rows())

    exprs: list[pl.Expr] = []
    for cid in category_ids:
        name = slug.get(cid, f"cat_{cid}")
        mask = pl.col("category_id") == cid
        exprs += [
            pl.col("amount_rub").filter(mask).sum().alias(f"spend_{name}"),
            mask.sum().alias(f"n_tx_{name}"),
        ]

    out = base.group_by("user_id").agg(exprs + totals_exprs())
    names = out.collect_schema().names()
    spend_cols = [c for c in names if c.startswith("spend_") and c != "spend_total"]
    tx_cols = [c for c in names if c.startswith("n_tx_") and c != "n_tx_total"]
    out = out.with_columns(
        [pl.col(c).fill_null(0) for c in spend_cols + tx_cols]
        + [(pl.col(c) / pl.col("spend_total")).alias(c.replace("spend_", "share_")) for c in spend_cols]
    )
    return out.sort("user_id")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--input", type=Path, default=DATA_DIR / "dataset_with_offer.parquet")
    parser.add_argument("--out", type=Path, default=None,
                        help="по умолчанию ../data/clients_categories.parquet или ../data/clients_wide.parquet")
    parser.add_argument("--format", choices=["long", "wide"], default="long")
    parser.add_argument("--categories", type=Path, default=DATA_DIR / "categories.parquet",
                        help="справочник категорий для названий колонок")
    parser.add_argument("--compression", default="zstd")
    args = parser.parse_args()

    if not args.input.exists():
        parser.error(f"нет файла: {args.input}")

    base = drop_evaluation(pl.scan_parquet(args.input)).filter(pl.col("amount_rub") > 0)
    cats = load_categories(args.categories)

    out = build_long(base, cats) if args.format == "long" else build_wide(base, cats)
    out_path = args.out or DATA_DIR / f"clients_{'categories' if args.format == 'long' else 'wide'}.parquet"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.sink_parquet(out_path, compression=args.compression, mkdir=True)

    result = pl.scan_parquet(out_path)
    rows = result.select(pl.len()).collect().item()
    users = result.select(pl.col("user_id").n_unique()).collect().item()
    cols = len(result.collect_schema())
    size_mb = out_path.stat().st_size / 1024**2

    print(f"{args.input} -> {out_path}")
    print(f"формат: {args.format} | строк: {rows:,} | клиентов: {users} | колонок: {cols} | {size_mb:.1f} МБ")
    if args.format == "long":
        per_user = result.group_by("user_id").agg(pl.len().alias("n")).select(pl.col("n").mean()).collect().item()
        print(f"категорий на клиента: {per_user:.1f}")


if __name__ == "__main__":
    main()
