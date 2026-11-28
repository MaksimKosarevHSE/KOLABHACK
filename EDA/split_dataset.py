"""Делит отфильтрованный датасет на два паркета: с акцией и без акции.

Акция определяется по `offer_rate_pct`: пусто = акции не было.
Альтернатива — `--by cashback`: акция = cashback_rub > 0 (только фактически выплаченный кешбэк).

Горизонт оценки 2025-10..2025-12 исключается из обоих сплитов: данных за него
в выгрузке нет, кэшбэк за эти месяцы считаем сами (см. horizon.py).

Работает лениво: scan_parquet -> filter -> sink_parquet, без загрузки в память.

Запуск:
    python split_dataset.py
    python split_dataset.py --by cashback
    python split_dataset.py --input ../data/dataset_filtered.parquet --out-dir ../data/splits
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import polars as pl

from horizon import EVAL_END, EVAL_START, drop_evaluation, evaluation_mask

# Скрипты лежат в EDA/, данные — в ../data. Пути не зависят от текущей папки.
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"


def condition_for(kind: str) -> pl.Expr:
    if kind == "offer":
        # 0 и пусто означают «акции не было», поэтому 0 тоже уходит в «без акции».
        col = pl.col("offer_rate_pct")
        return col.is_not_null() & (col > 0)
    if kind == "cashback":
        return pl.col("cashback_rub") > 0
    raise ValueError(kind)


def stats(path: Path) -> tuple[int, int, str, str, float]:
    lf = pl.scan_parquet(path)
    rows, users = lf.select(pl.len(), pl.col("user_id").n_unique()).collect().row(0)
    lo, hi = lf.select(
        pl.col("month").min().alias("lo"), pl.col("month").max().alias("hi")
    ).collect().row(0)
    return rows, users, lo, hi, path.stat().st_size / 1024**2


def split(src: Path, out_with: Path, out_without: Path, kind: str, compression: str) -> None:
    started = time.perf_counter()
    cond = condition_for(kind)
    lf = pl.scan_parquet(src)

    # Горизонт оценки не должен попасть ни в один сплит.
    eval_rows = lf.filter(evaluation_mask()).select(pl.len()).collect().item()
    lf = drop_evaluation(lf)
    total = lf.select(pl.len()).collect().item()

    out_with.parent.mkdir(parents=True, exist_ok=True)
    lf.filter(cond).sink_parquet(out_with, compression=compression, mkdir=True)
    lf.filter(cond.not_()).sink_parquet(out_without, compression=compression, mkdir=True)

    print(f"{src} -> {out_with.parent}")
    print(f"правило: {kind}")
    print(f"горизонт оценки {EVAL_START}..{EVAL_END}: исключено {eval_rows:,} строк "
          f"(в сплиты не попадают)\n")
    print(f"{'':12} {'строк':>10} {'доля':>7} {'клиентов':>9} {'период':>19} {'МБ':>6}")
    for name, path in (("с акцией", out_with), ("без акции", out_without)):
        rows, users, lo, hi, size = stats(path)
        print(f"{name:12} {rows:10,} {100 * rows / total:6.2f}% {users:9} {lo}..{hi} {size:6.1f}")

    ok = sum(stats(p)[0] for p in (out_with, out_without)) == total
    print(f"\nвсего строк: {total:,} | сумма частей совпадает: {'OK' if ok else 'ОШИБКА'}")
    print(f"время: {time.perf_counter() - started:.1f} с")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--input", type=Path, default=DATA_DIR / "dataset_filtered.parquet")
    parser.add_argument("--out-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--with-name", default="dataset_with_offer.parquet")
    parser.add_argument("--without-name", default="dataset_without_offer.parquet")
    parser.add_argument("--by", choices=["offer", "cashback"], default="offer",
                        help="offer: offer_rate_pct заполнен; cashback: cashback_rub > 0")
    parser.add_argument("--compression", default="zstd")
    args = parser.parse_args()

    if not args.input.exists():
        parser.error(f"нет файла: {args.input}")

    split(
        src=args.input,
        out_with=args.out_dir / args.with_name,
        out_without=args.out_dir / args.without_name,
        kind=args.by,
        compression=args.compression,
    )


if __name__ == "__main__":
    main()
