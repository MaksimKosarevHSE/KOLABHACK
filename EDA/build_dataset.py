"""Собирает один широкий parquet из набора parquet-файлов через ленивый API Polars.

Схема соединений (все join'ы left, база — transactions):

    transactions
      |-- users        on user_id
      |-- cards        on user_id, card_index
      |-- categories   on category_id
      |-- mcc_catalog  on mcc
      |-- offers_log   on user_id, month, category_id   (month = "YYYY-MM" из ts)

Колонки справочников получают префикс (u_, card_, cat_, mcc_, offer_),
чтобы не было коллизий: например, region есть и в transactions, и в users.
Ничего не читается в память целиком: scan_parquet -> lazy join -> sink_parquet.

Примеры:
    python build_dataset.py
    python build_dataset.py --out ../data/dataset.parquet --how inner
    python build_dataset.py --skip offers_log --explain
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import polars as pl

# Скрипты лежат в EDA/, данные — в ../data. Пути не зависят от текущей папки.
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"


@dataclass(frozen=True)
class Dimension:
    """Описание одного parquet-файла, который присоединяется к transactions."""

    name: str
    file: str
    keys: tuple[str, ...]
    prefix: str
    needs_month: bool = False  # добавить month (из ts) перед join'ом


DIMENSIONS: tuple[Dimension, ...] = (
    Dimension("users", "users.parquet", ("user_id",), "u_"),
    Dimension("cards", "cards.parquet", ("user_id", "card_index"), "card_"),
    Dimension("categories", "categories.parquet", ("category_id",), "cat_"),
    Dimension("mcc_catalog", "mcc_catalog.parquet", ("mcc",), "mcc_"),
    Dimension(
        "offers_log",
        "offers_log.parquet",
        ("user_id", "month", "category_id"),
        "offer_",
        needs_month=True,
    ),
)


def scan(path: Path) -> pl.LazyFrame:
    if not path.exists():
        raise FileNotFoundError(f"нет файла: {path}")
    return pl.scan_parquet(path)


def ensure_month(lf: pl.LazyFrame, ts: str = "ts", out: str = "month") -> pl.LazyFrame:
    """Достаёт месяц "YYYY-MM" из ts (строка или datetime) лениво."""
    dtype = lf.collect_schema()[ts]
    if dtype == pl.String:
        expr = pl.col(ts).str.slice(0, 7)
    else:
        expr = pl.col(ts).dt.strftime("%Y-%m")
    return lf.with_columns(expr.alias(out))


def align_key_dtypes(
    base: pl.LazyFrame, dim: pl.LazyFrame, keys: tuple[str, ...]
) -> pl.LazyFrame:
    """Приводит ключи справочника к типам базы, если они разошлись."""
    base_schema = base.collect_schema()
    dim_schema = dim.collect_schema()
    missing = [k for k in keys if k not in base_schema or k not in dim_schema]
    if missing:
        raise KeyError(f"нет ключей {missing} в одной из таблиц")
    casts = [
        pl.col(k).cast(base_schema[k]) for k in keys if dim_schema[k] != base_schema[k]
    ]
    return dim.with_columns(casts) if casts else dim


def join_dimension(
    base: pl.LazyFrame,
    path: Path,
    keys: tuple[str, ...],
    prefix: str,
    how: str,
) -> pl.LazyFrame:
    dim = align_key_dtypes(base, scan(path), keys)
    key_set = set(keys)
    # Все неключевые колонки переименовываем с префиксом, чтобы join не плодил суффиксы.
    dim = dim.select(
        [pl.col(k) for k in keys]
        + [pl.col(c).alias(f"{prefix}{c}") for c in dim.collect_schema().names() if c not in key_set]
    )
    return base.join(dim, on=list(keys), how=how, coalesce=True)


def build(
    data_dir: Path,
    out: Path,
    how: str,
    compression: str,
    skip: set[str],
    explain: bool,
) -> None:
    dims = [d for d in DIMENSIONS if d.name not in skip]
    started = time.perf_counter()

    lf = scan(data_dir / "transactions.parquet")
    if any(d.needs_month for d in dims):
        lf = ensure_month(lf)
    for d in dims:
        lf = join_dimension(lf, data_dir / d.file, d.keys, d.prefix, how)

    if explain:
        print(lf.explain())

    out.parent.mkdir(parents=True, exist_ok=True)
    lf.sink_parquet(out, compression=compression, mkdir=True)

    result = pl.scan_parquet(out)
    rows = result.select(pl.len()).collect().item()
    cols = len(result.collect_schema())
    size_mb = out.stat().st_size / 1024**2
    elapsed = time.perf_counter() - started

    print(f"готово: {out}")
    print(f"строк: {rows:,} | колонок: {cols} | размер: {size_mb:.1f} МБ | {elapsed:.1f} с")
    print("схема:")
    for name, dtype in result.collect_schema().items():
        print(f"  {name}: {dtype}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="папка с parquet (по умолчанию ../data)")
    parser.add_argument("--out", type=Path, default=DATA_DIR / "dataset.parquet", help="куда писать результат")
    parser.add_argument("--how", choices=["left", "inner"], default="left", help="тип join (по умолчанию left)")
    parser.add_argument("--compression", default="zstd", help="сжатие parquet (по умолчанию zstd)")
    parser.add_argument(
        "--skip",
        nargs="*",
        default=[],
        choices=[d.name for d in DIMENSIONS],
        help="справочники, которые не нужно присоединять",
    )
    parser.add_argument("--explain", action="store_true", help="напечатать ленивый план запроса")
    args = parser.parse_args()

    build(
        data_dir=args.data_dir,
        out=args.out,
        how=args.how,
        compression=args.compression,
        skip=set(args.skip),
        explain=args.explain,
    )


if __name__ == "__main__":
    main()
