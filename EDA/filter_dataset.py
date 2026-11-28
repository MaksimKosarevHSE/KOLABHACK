"""Готовит датасет к обучению: чистит качество данных и убирает лишние колонки.

Учитывает четыре проблемы исходника:
    1. операции с ошибкой  -> удаляются (47 тыс. строк, error is not null);
    2. возвраты            -> остаются, но получают флаг is_refund=1
                              (или удаляются с --positive-only);
    3. пропуски            -> флаги <col>_is_missing, опционально заполнение
                              (--missing impute: категории -> "unknown", числа -> медиана);
    4. варианты написания  -> нормализуются: u_gender 10 -> 2, u_education_level 15 -> 4,
                              u_marital_status 14 -> 4, плюс housing/employment/segment/channel/card_type.

Скрипт работает лениво (scan_parquet -> filter/with_columns/drop -> sink_parquet),
поэтому его можно запускать на полных 3 млн строк без загрузки в память.

История акций сохранена как признак:
    - cashback_rub = 0  -> акции не было (2024) или по операции не начислено;
    - offer_rate_pct пусто -> акции не было, значение 1..10 -> ставка акции.
Нули и пропуски здесь несут смысл «до акции / без акции», а не являются утечкой.

Оставлены ключи `user_id` и `month` — они нужны для агрегации и джойнов,
но в модель как признаки их подавать нельзя.

Запуск:
    python filter_dataset.py                      # ../data/dataset.parquet -> ../data/dataset_filtered.parquet
    python filter_dataset.py --list               # показать план без записи
    python filter_dataset.py --missing impute     # заполнить пропуски (категории + медианы)
    python filter_dataset.py --positive-only      # дополнительно убрать возвраты
    python filter_dataset.py --raw-categories     # не нормализовать написания
    python filter_dataset.py --fill-treatment     # offer_rate_pct: пусто -> 0 (нет акции)
    python filter_dataset.py --drop-treatment     # убрать историю акций, если нужен только baseline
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
        "error": "98% пусто; использован как фильтр ошибочных операций",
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

# Канонические значения: ключи — после strip + lower.
NORMALIZE: dict[str, dict[str, str]] = {
    "u_gender": {"f": "Female", "female": "Female", "m": "Male", "male": "Male"},
    "u_education_level": {
        "secondary": "secondary",
        "vocational": "vocational",
        "bachelor": "bachelor",
        "master_plus": "master_plus",
    },
    "u_marital_status": {
        "single": "single",
        "married": "married",
        "divorced": "divorced",
        "widowed": "widowed",
    },
    "u_housing_type": {
        "owned": "owned",
        "mortgage": "mortgage",
        "rent": "rent",
        "with_parents": "with_parents",
    },
    "u_employment_type": {
        "employed": "employed",
        "self_employed": "self_employed",
        "pensioner": "pensioner",
        "student": "student",
        "unemployed": "unemployed",
    },
    "u_income_kind": {"wage": "wage", "pension": "pension"},
    "u_segment": {"mass": "mass", "affluent": "affluent", "premium": "premium"},
    "channel": {"chip": "Chip", "nfc": "NFC", "online": "Online"},
    "card_card_type": {"debit": "Debit", "credit": "Credit", "prepaid": "Prepaid"},
}

# Пропуски, которые имеет смысл отслеживать флагами.
MISSING_FLAG_COLS = (
    "u_income_rub_year",
    "u_education_level",
    "u_marital_status",
    "u_children_under18",
    "u_housing_type",
    "u_has_car",
)


def flatten_drops() -> dict[str, str]:
    return {col: reason for group in DROP_COLUMNS.values() for col, reason in group.items()}


def normalize_categories(lf: pl.LazyFrame) -> pl.LazyFrame:
    schema = lf.collect_schema()
    exprs = []
    for col, mapping in NORMALIZE.items():
        if col not in schema or schema[col] != pl.String:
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
    return lf.with_columns(exprs) if exprs else lf


def add_missing_flags(lf: pl.LazyFrame, drop: dict[str, str]) -> tuple[pl.LazyFrame, list[str]]:
    schema = lf.collect_schema()
    cols = [c for c in MISSING_FLAG_COLS if c in schema and c not in drop]
    if not cols:
        return lf, []
    flags = [pl.col(c).is_null().cast(pl.Int8).alias(f"{c}_is_missing") for c in cols]
    return lf.with_columns(flags), cols


def impute_missing(lf: pl.LazyFrame, cols: list[str]) -> pl.LazyFrame:
    schema = lf.collect_schema()
    cat = [c for c in cols if schema[c] == pl.String]
    num = [c for c in cols if schema[c] != pl.String]

    if cat:
        lf = lf.with_columns([pl.col(c).fill_null("unknown") for c in cat])
    if num:
        medians = lf.select([pl.col(c).median().alias(c) for c in num]).collect().row(0, named=True)
        lf = lf.with_columns(
            [pl.col(c).fill_null(pl.lit(medians[c]).cast(schema[c])) for c in num]
        )
    return lf


def print_plan(columns: list[str], drop: dict[str, str], missing_mode: str) -> None:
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

    print("\n  Качество данных:")
    print("    ошибки          удаляются (error is not null)")
    print("    возвраты        остаются с флагом is_refund=1")
    if missing_mode == "flag":
        print("    пропуски        флаги <col>_is_missing")
    elif missing_mode == "impute":
        print('    пропуски        заполняются: категории -> "unknown", числа -> медиана')
    else:
        print("    пропуски        остаются как есть")
    print("    написания       нормализуются (gender, education, marital, housing, ...)")

    keys = [c for c in ("user_id", "month") if c in columns]
    features = [c for c in columns if c not in drop and c not in keys]
    print(f"\nКлючи (не признаки): {', '.join(keys)}")
    print(f"Останется признаков: {len(features)} (+ флаги пропусков)")
    print(f"  {', '.join(features)}")


def build(
    src: Path,
    out: Path,
    drop: dict[str, str],
    drop_failed: bool,
    positive_only: bool,
    missing_mode: str,
    normalize: bool,
    fill_treatment: bool,
    compression: str,
) -> None:
    started = time.perf_counter()
    lf = pl.scan_parquet(src)
    schema = lf.collect_schema()
    rows_before = lf.select(pl.len()).collect().item()

    # 1. Операции с ошибкой: считаем и убираем до удаления колонки error.
    failed = 0
    if drop_failed:
        failed = lf.filter(pl.col("error").is_not_null()).select(pl.len()).collect().item()
        lf = lf.filter(pl.col("error").is_null())

    # 2. Возвраты: по умолчанию остаются, но помечаются.
    if positive_only:
        lf = lf.filter(pl.col("amount_rub") > 0)
    lf = lf.with_columns((pl.col("amount_rub") < 0).cast(pl.Int8).alias("is_refund"))

    # 4. Варианты написания -> канонические значения.
    if normalize:
        lf = normalize_categories(lf)

    # 3. Пропуски: флаги и (опционально) заполнение.
    lf, flag_cols = add_missing_flags(lf, drop)
    if missing_mode == "impute" and flag_cols:
        lf = impute_missing(lf, flag_cols)

    existing = [c for c in drop if c in schema.names()]
    lf = lf.drop(existing)

    if fill_treatment and "offer_rate_pct" in lf.collect_schema().names():
        lf = lf.with_columns(pl.col("offer_rate_pct").fill_null(0))

    out.parent.mkdir(parents=True, exist_ok=True)
    lf.sink_parquet(out, compression=compression, mkdir=True)

    result = pl.scan_parquet(out)
    rows_after = result.select(pl.len()).collect().item()
    refunds = result.select(pl.col("is_refund").sum()).collect().item()
    kept = result.collect_schema().names()
    size_mb = out.stat().st_size / 1024**2
    elapsed = time.perf_counter() - started

    print(f"\n{src} -> {out}")
    print(f"строк: {rows_before:,} -> {rows_after:,} "
          f"(ошибок удалено {failed:,}, возвратов в файле {refunds:,})")
    print(f"колонок: {len(schema)} -> {len(kept)} (удалено {len(existing)}, добавлено флагов {len(flag_cols)})")
    print(f"размер: {size_mb:.1f} МБ | время: {elapsed:.1f} с")
    print(f"признаков без ключей: {len([c for c in kept if c not in ('user_id', 'month')])}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--input", type=Path, default=DATA_DIR / "dataset.parquet")
    parser.add_argument("--out", type=Path, default=DATA_DIR / "dataset_filtered.parquet")
    parser.add_argument("--missing", choices=["keep", "flag", "impute"], default="flag",
                        help="что делать с пропусками (по умолчанию flag)")
    parser.add_argument("--raw-categories", action="store_true",
                        help="не нормализовать варианты написания")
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
        print_plan(pl.scan_parquet(args.input).collect_schema().names(), drop, args.missing)
        return

    build(
        src=args.input,
        out=args.out,
        drop=drop,
        drop_failed=not args.keep_failed,
        positive_only=args.positive_only,
        missing_mode=args.missing,
        normalize=not args.raw_categories,
        fill_treatment=args.fill_treatment,
        compression=args.compression,
    )


if __name__ == "__main__":
    main()
