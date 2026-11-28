"""Готовит датасет к обучению: убирает ID и дубли категорий.

Скрипт работает лениво (scan_parquet -> filter/drop -> sink_parquet), поэтому
его можно запускать на полных 3 млн строк без загрузки в память.

История акций сохранена как признак:
    - cashback_rub = 0  -> акции не было (2024) или по операции не начислено;
    - offer_rate_pct пусто -> акции не было, значение 1..10 -> ставка акции.
Нули и пропуски здесь несут смысл «до акции / без акции», а не являются утечкой.

Оставлены ключи `user_id` и `month` — они нужны для агрегации и джойнов,
но в модель как признаки их подавать нельзя.

Запуск:
    python filter_dataset.py                      # ../data/dataset.parquet -> ../data/dataset_filtered.parquet
    python filter_dataset.py --list               # только показать, что и почему будет выброшено
    python filter_dataset.py --positive-only      # дополнительно убрать возвраты
    python filter_dataset.py --fill-treatment     # offer_rate_pct: пусто -> 0 (нет акции)
    python filter_dataset.py --drop-treatment     # убрать историю акций, если нужен только baseline
    python filter_dataset.py --drop-extra merchant_city u_num_cards
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import polars as pl

# Скрипты лежат в EDA/, данные — в ../data. Пути не зависят от текущей папки.
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

# История акций: оставляем по умолчанию, это наблюдаемое поведение, а не утечка.
TREATMENT_COLUMNS: dict[str, str] = {
    "cashback_rub": "0 = акции не было или не начислено, >0 = выплата по акции",
    "offer_rate_pct": "пусто = акции не было, 1..10 = ставка назначенной акции",
}

# Причина удаления по группам. Порядок колонок сохраняется в отчёте.
DROP_COLUMNS: dict[str, dict[str, str]] = {
    "ID и технические поля": {
        "tx_id": "уникальный идентификатор операции",
        "card_index": "позиция карты в списке клиента, не признак",
        "merchant_id": "43 тыс. уникальных значений, фактически ID точки",
        "ts": "сырая строка времени; вместо неё нужны hour/weekday",
        "error": "98% пусто; полезнее как фильтр ошибочных операций",
        "card_open_ym": "сырой месяц открытия; информативнее срок карты в месяцах",
    },
    "Дубли и константы": {
        "mcc_category_id": "побитовый дубль category_id",
        "cat_slug": "1:1 с category_id",
        "cat_name": "1:1 с category_id",
        "cat_eligible": "константа внутри категории",
        "cat_m_c": "константа внутри категории (доходность)",
        "cat_r_max_pct": "константа внутри категории (лимит ставки)",
        "mcc_mcc_description": "1:1 с mcc",
        "region": "374 тыс. пропусков (онлайн), дублирует merchant_city",
        "u_home_city": "58 вариантов с опечатками, дублирует u_region",
        "u_birth_year": "возраст уже есть в u_age_at_window_end",
        "u_birth_month": "возраст уже есть в u_age_at_window_end",
        "u_salary_day": "0 у незарплатных, дублирует u_is_salary_client",
    },
}


def flatten_drops() -> dict[str, str]:
    return {col: reason for group in DROP_COLUMNS.values() for col, reason in group.items()}


def print_plan(columns: list[str], drop: dict[str, str]) -> None:
    print("Колонки к удалению:")
    for group, items in DROP_COLUMNS.items():
        present = [(c, r) for c, r in items.items() if c in drop]
        if not present:
            continue
        print(f"\n  {group}:")
        for col, reason in present:
            print(f"    - {col:22} {reason}")

    treatment = [c for c in TREATMENT_COLUMNS if c in columns and c not in drop]
    if treatment:
        print("\n  История акций (сохранена):")
        for col in treatment:
            print(f"    + {col:22} {TREATMENT_COLUMNS[col]}")

    keys = [c for c in ("user_id", "month") if c in columns]
    features = [c for c in columns if c not in drop and c not in keys]
    print(f"\nКлючи (не признаки): {', '.join(keys)}")
    print(f"Останется признаков: {len(features)}")
    print(f"  {', '.join(features)}")


def build(
    src: Path,
    out: Path,
    drop: dict[str, str],
    drop_failed: bool,
    positive_only: bool,
    fill_treatment: bool,
    compression: str,
) -> None:
    started = time.perf_counter()
    lf = pl.scan_parquet(src)
    schema = lf.collect_schema().names()
    rows_before = lf.select(pl.len()).collect().item()

    # Сначала фильтруем строки — колонку error удаляем только после этого.
    if drop_failed:
        lf = lf.filter(pl.col("error").is_null())
    if positive_only:
        lf = lf.filter(pl.col("amount_rub") > 0)

    existing = [c for c in drop if c in schema]
    lf = lf.drop(existing)

    if fill_treatment and "offer_rate_pct" in lf.collect_schema().names():
        lf = lf.with_columns(pl.col("offer_rate_pct").fill_null(0))

    out.parent.mkdir(parents=True, exist_ok=True)
    lf.sink_parquet(out, compression=compression, mkdir=True)

    result = pl.scan_parquet(out)
    rows_after = result.select(pl.len()).collect().item()
    kept = result.collect_schema().names()
    size_mb = out.stat().st_size / 1024**2
    elapsed = time.perf_counter() - started

    print(f"\n{src} -> {out}")
    print(f"строк: {rows_before:,} -> {rows_after:,} (удалено {rows_before - rows_after:,})")
    print(f"колонок: {len(schema)} -> {len(kept)} (удалено {len(existing)})")
    print(f"размер: {size_mb:.1f} МБ | время: {elapsed:.1f} с")
    print(f"признаков без ключей: {len([c for c in kept if c not in ('user_id', 'month')])}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--input", type=Path, default=DATA_DIR / "dataset.parquet")
    parser.add_argument("--out", type=Path, default=DATA_DIR / "dataset_filtered.parquet")
    parser.add_argument("--drop-treatment", action="store_true",
                        help="удалить cashback_rub и offer_rate_pct (только baseline-признаки)")
    parser.add_argument("--fill-treatment", action="store_true",
                        help="offer_rate_pct: пусто -> 0 (акции не было)")
    parser.add_argument("--keep-failed", action="store_true",
                        help="оставить операции с ошибкой (по умолчанию 47 тыс. строк отбрасываются)")
    parser.add_argument("--positive-only", action="store_true",
                        help="оставить только положительные суммы (убрать возвраты)")
    parser.add_argument("--drop-extra", nargs="*", default=[], metavar="COL",
                        help="дополнительно удалить колонки")
    parser.add_argument("--keep-extra", nargs="*", default=[], metavar="COL",
                        help="не удалять колонки из стандартного списка")
    parser.add_argument("--compression", default="zstd")
    parser.add_argument("--list", action="store_true", help="показать план и выйти")
    args = parser.parse_args()

    if not args.input.exists():
        parser.error(f"нет файла: {args.input}")

    drop = flatten_drops()
    if args.drop_treatment:
        drop.update({col: "удалено через --drop-treatment" for col in TREATMENT_COLUMNS})
    for col in args.keep_extra:
        drop.pop(col, None)
    drop.update({col: "удалено через --drop-extra" for col in args.drop_extra})

    if args.list:
        print_plan(pl.scan_parquet(args.input).collect_schema().names(), drop)
        return

    build(
        src=args.input,
        out=args.out,
        drop=drop,
        drop_failed=not args.keep_failed,
        positive_only=args.positive_only,
        fill_treatment=args.fill_treatment,
        compression=args.compression,
    )


if __name__ == "__main__":
    main()
